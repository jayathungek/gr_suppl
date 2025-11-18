from pathlib import Path

import wandb
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lrsch

from affectembed.models.model import EmoClassifier
from affectembed.train.metrics import WandbCtx
from affectembed.data.dataloading import load_data
from affectembed.visualise import Visualiser
from affectembed.utils import get_sorted_checkpoints, build_run_name, ConfusionMatrixMeter, save_model


def start_finetune(config, run_prefix, pretrain_name, epoch=None):
    run_name = build_run_name(config, run_prefix)
    epochs = config["training"]["epochs"]
    warmup_epochs = config["training"]["warmup_epochs"]
    scheduler_factor = config["training"]["lr_schedule_k"]
    batch_sz = config["training"]["batch_size"]
    learning_rate = float(config["training"]["learning_rate"])
    ds_to_use = config["training"]["dataset"]
    saved_models_path = Path(config["training"]["model_dir"])
    run_path = saved_models_path / run_name
    num_labels = len(config["datasets"][ds_to_use]["label_mapping"].keys())
    data_split = [float(n) for n in config["training"]["data_split"]]

    
    # load pretrained_checkpoint
    all_pt_checkpoints = get_sorted_checkpoints(saved_models_path / f"{pretrain_name}", epoch=epoch)
    if len(all_pt_checkpoints) > 0:
        best = all_pt_checkpoints[0]
        print(f"Loading from best pretrained checkpoint: {best}")
        save_items = torch.load(best)
        pretrained_model_dict = save_items["model_state_dict"]
    else:
        print(f"@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
        print(f"WARNING! NO PRETRAINED CHECKPOINT FOUND FOR {pretrain_name}. USING UNTRAINED MODEL AS BACKBONE!")
        print(f"@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
        pretrained_model_dict = None
            
    emocls = EmoClassifier(config, pretrained_model_dict, num_labels).cuda()
    emocls = nn.DataParallel(emocls, device_ids=[0, 1])

    scaler = torch.cuda.amp.GradScaler(enabled=True)
    optimiser = torch.optim.AdamW(emocls.parameters(), betas=(0.9, 0.999), lr=learning_rate, weight_decay=1.0/batch_sz)
    scheduler = lrsch.ConstantLR(optimizer=optimiser, factor=scheduler_factor, total_iters=warmup_epochs)
    loss_func = nn.CrossEntropyLoss(label_smoothing=0.1)
    trainloader, testloader = load_data(config, batch_sz=batch_sz, data_split=data_split)

    curr_epoch = 0
    best_test_acc = 0

    if not run_path.exists():
        run_path.mkdir(exist_ok=True)
    else:
        all_checkpoints = get_sorted_checkpoints(run_path)
        if len(all_checkpoints) > 0:
            best_chkpt = all_checkpoints[0]
            print(f"Run exists, loading from checkpoint: {best_chkpt}")
            save_items = torch.load(best_chkpt)
            emocls.load_state_dict(save_items["model_state_dict"])
            optimiser.load_state_dict(save_items["optimizer_dict"])
            scaler.load_state_dict(save_items["scaler_dict"])
            curr_epoch = save_items["epoch"] + 1

    try:
        with WandbCtx(config["project_name"], run_name=run_name, config=config, enabled=config["log_wandb"]) as run:
            for epoch in range(curr_epoch, epochs):
                curr_epoch = epoch
                train_loss, train_acc, _ = finetune_train_step(curr_epoch, emocls, num_labels, trainloader, loss_func, optimiser, scaler)
                test_loss, test_acc, test_confmat = finetune_test_step(curr_epoch, emocls, num_labels, testloader, loss_func)
                scheduler.step()
                print(f"Epoch {curr_epoch} train loss: {train_loss.item():.3f} | train acc: {train_acc:.3f}")
                print(f"Epoch {curr_epoch} test loss: {test_loss.item():.3f} | test acc: {test_acc:.3f}")

                if test_acc > best_test_acc:
                    best_test_acc = test_acc
                    save_model(
                        run_path,
                        curr_epoch,
                        emocls,
                        optimiser,
                        scaler,
                        acc=test_acc,
                        confmat=test_confmat
                    )
                 
                if config["log_wandb"]:
                    wandb.log({
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "test_loss": test_loss,
                        "test_acc": test_acc,
                    })
    except (Exception, KeyboardInterrupt) as e:
        import traceback
        print(f"Fatal error: {traceback.format_exc()}")
    finally:
        save_model(
            run_path,
            curr_epoch,
            emocls,
            optimiser,
            scaler,
            acc=test_acc,
            confmat=test_confmat
        )


def finetune_train_step(epoch, net, num_labels, dataloader, loss_func, opt, scaler):
    confm = ConfusionMatrixMeter(
        num_classes=num_labels
    )
    net.train()
    msg_len = 0
    total_correct = 0
    total_seen = 0
    for i, batch in enumerate(dataloader):
        video_frames = batch["video_features"].cuda()
        spec = batch["audio_features"].cuda()
        labels = batch["emo_labels"].cuda().squeeze()
        batch_sz = labels.shape[0]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True), torch.backends.cuda.sdp_kernel(enable_flash=False):
            emo_logits = net(epoch, video_frames, spec)
            loss = loss_func(emo_logits, labels)

            predictions = torch.argmax(emo_logits, dim=1)
            confm.update(predictions.cpu(), labels.cpu())
            total_correct += int(torch.eq(predictions, labels).sum())
            total_seen += batch_sz
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        acc = 100 * total_correct / total_seen
        msg = f"Minibatch {i} train loss: {loss.item()}, train acc {acc:.3f}% | Batch progress: {100 * i / len(dataloader):.1f}%"
        clear = ' ' * msg_len
        if i < len(dataloader) - 1:
            print(f"\r{clear}\r{msg}", end='')
        else:
            print(msg)
        msg_len = len(msg)
    return loss, acc, confm


def finetune_test_step(epoch, net, num_labels, dataloader, loss_func):
    confm = ConfusionMatrixMeter(
        num_classes=num_labels
    )
    net.eval()
    msg_len = 0
    total_correct = 0
    total_seen = 0
    for i, batch in enumerate(dataloader):
        video_frames = batch["video_features"].cuda()
        spec = batch["audio_features"].cuda()
        labels = batch["emo_labels"].cuda().squeeze()
        batch_sz = labels.shape[0]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True), torch.backends.cuda.sdp_kernel(enable_flash=False), torch.no_grad():
            emo_logits = net(epoch, video_frames, spec)
            loss = loss_func(emo_logits, labels)
            predictions = torch.argmax(emo_logits, dim=1)
            confm.update(predictions.cpu(), labels.cpu())
            total_correct += int(torch.eq(predictions, labels).sum())
            total_seen += batch_sz


        acc = 100 * total_correct / total_seen
        msg = f"Minibatch {i} test loss: {loss.item()}, test_acc: {acc:.3f}% | Batch progress: {100 * i / len(dataloader):.1f}%"
        clear = ' ' * msg_len
        if i < len(dataloader) - 1:
            print(f"\r{clear}\r{msg}", end='')
        else:
            print(msg)
        msg_len = len(msg)
    return loss, acc, confm
