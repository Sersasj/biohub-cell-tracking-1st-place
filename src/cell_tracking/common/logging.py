"""Minimal optional W&B logging alongside local training logs."""

from contextlib import contextmanager


def add_logging_argument(parser):
    """Enable W&B when a project is supplied."""
    parser.add_argument("--wandb-project", help="W&B project; omit to use local logs only")


def lightning_loggers(output, project, name):
    """Keep CSV logs and optionally send the small metric set to W&B."""
    from pytorch_lightning.loggers import CSVLogger

    loggers = [CSVLogger(output, name="metrics")]
    if project:
        from pytorch_lightning.loggers import WandbLogger

        loggers.append(WandbLogger(project=project, name=name, save_dir=str(output), log_model=False))
    return loggers


@contextmanager
def training_run(project, name, output, config):
    """Start and finish an optional W&B run for a plain PyTorch trainer."""
    run = None
    if project:
        import wandb

        run = wandb.init(project=project, name=name, dir=str(output), config=config)
    try:
        yield run
    finally:
        if run is not None:
            run.finish()
