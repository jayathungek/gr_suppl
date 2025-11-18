from pathlib import Path

import wandb
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lrsch
import torch.nn.functional as F

from affectembed.losses import MultimodalLoss
from affectembed.train.metrics import WandbCtx
from affectembed.data.dataloading import load_data
from affectembed.visualise import Visualiser
from affectembed.utils import get_sorted_checkpoints, build_run_name, save_model


def start_pretrain(config, model, run_prefix):
    run_name = build_run_name(config, run_prefix)
    epochs = config["training"]["epochs"]
    save_freq = config["training"]["save_freq"]
    grl_warmup = config["training"]["grad_reversal_warmup"]
    scheduler_factor = config["training"]["lr_schedule_k"]
    batch_sz = config["training"]["batch_size"]
    learning_rate = float(config["training"]["learning_rate"])
    saved_models_path = Path(config["training"]["model_dir"])
    run_path = saved_models_path / run_name
    data_split = [float(n) for n in config["training"]["data_split"]]
            

    evae = model(config).cuda()
    print(f"Using model: {evae.__class__.__name__}")
    evae = nn.DataParallel(evae, device_ids=[0, 1])

    scaler = torch.cuda.amp.GradScaler(enabled=True)
    optimiser = torch.optim.AdamW(evae.parameters(), betas=(0.9, 0.999), lr=learning_rate, weight_decay=1.0/batch_sz)
    scheduler = lrsch.ConstantLR(optimizer=optimiser, factor=scheduler_factor, total_iters=epochs)
    loss_func = MultimodalLoss()
    dataloader, _ = load_data(config, batch_sz=batch_sz, data_split=data_split)
    vis = Visualiser(config)
    curr_epoch = 0

    if not run_path.exists():
        run_path.mkdir(exist_ok=True)
    else:
        all_checkpoints = get_sorted_checkpoints(run_path)
        if len(all_checkpoints) > 0:
            best_chkpt = all_checkpoints[0]
            print(f"Run exists, loading from checkpoint: {best_chkpt}")
            save_items = torch.load(best_chkpt)
            evae.load_state_dict(save_items["model_state_dict"])
            optimiser.load_state_dict(save_items["optimizer_dict"])
            scaler.load_state_dict(save_items["scaler_dict"])
            curr_epoch = save_items["epoch"] + 1

    try:
        with WandbCtx(config["project_name"], run_name=run_name, config=config, enabled=config["log_wandb"]) as run:
            for epoch in range(curr_epoch, epochs):
                curr_epoch = epoch
                train_loss = grl_pretrain_step(epoch, config, evae, dataloader, loss_func, optimiser, scaler)
                scheduler.step()
                print(f"Epoch {curr_epoch} loss: {train_loss.item():.3f}")

                # if epoch % save_freq == 0 or (epoch == warmup_epochs - 1) or (epoch == warmup_epochs):
                if epoch >= grl_warmup and epoch % save_freq == 0:
                    save_model(
                        run_path,
                        curr_epoch,
                        evae,
                        optimiser,
                        scaler,
                        loss=train_loss
                    )
                elif epoch == (grl_warmup - 1):
                    save_model(
                        run_path,
                        curr_epoch,
                        evae,
                        optimiser,
                        scaler,
                        loss=train_loss
                    )
                if config["log_wandb"]:
                    wandb.log({
                        "train_loss": train_loss
                    }, step=curr_epoch)
    except (Exception, KeyboardInterrupt) as e:
        import traceback
        print(f"Fatal error: {traceback.format_exc()}")
    finally:
        save_model(
            run_path,
            curr_epoch,
            evae,
            optimiser,
            scaler,
            loss=train_loss
        )
        all_checkpoints = get_sorted_checkpoints(run_path)
        if len(all_checkpoints) > 0:
            best_chkpt = all_checkpoints[0]
            vis.do_inference_and_save_embeddings(best_chkpt)


def grl_pretrain_step(epoch, config, net, dataloader, loss_func, opt, scaler):
    net.train()
    msg_len = 0
    max_grl_wt = config["training"]["grad_reversal_max_weight"]
    epoch_ramp = config["training"]["grad_reversal_ramp_epochs"]
    warmup = config["training"]["grad_reversal_warmup"]
    if epoch < warmup:
        lambd = 0.0
    else:
        progress = min(1.0, (epoch - warmup) / epoch_ramp)
        lambd = max_grl_wt * progress

    for i, batch in enumerate(dataloader):
        video_frames = batch["video_features"]
        spec = batch["audio_features"]
        other_labels = batch["other_labels"]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True), torch.backends.cuda.sdp_kernel(enable_flash=False):
            model_outputs = net(
                epoch,
                video_frames,
                spec
            )
            v = model_outputs["video"]["embeddings"]
            a = model_outputs["audio"]["embeddings"]

            video_mm_loss = loss_func(model_outputs)

            if (v is not None) and (a is not None):
                embeds = torch.cat((v, a), dim=1)
            else:
                embeds = next(item for item in [v, a] if item is not None)

            if lambd > 0:
                speaker_logits = net.module.speaker_adversarial_net(embeds, lambda_=lambd)
                speaker_labels = torch.tensor([int(s['speaker_id']) for s in other_labels]).cuda()
                speaker_loss = F.cross_entropy(speaker_logits, speaker_labels)
            else:
                speaker_loss = torch.tensor(0).cuda()

            loss = video_mm_loss + speaker_loss
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        msg = f"Minibatch {i} loss: {loss.item()} | Batch progress: {100 * i / len(dataloader):.1f}%"
        clear = ' ' * msg_len
        if i < len(dataloader) - 1:
            print(f"\r{clear}\r{msg}", end='')
        else:
            print(msg)
        msg_len = len(msg)
    return loss