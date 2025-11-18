from affectembed.utils import get_config


def get_default_config(pretrain=True):
    if pretrain:
        config = get_config("affectembed/configs/config_pretrain.yml")
    else:
        config = get_config("affectembed/configs/config_visualise.yml")
    return config