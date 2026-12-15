"""Command line entry point for ICON."""
from main import Config, parser


def main():
    cli = parser()
    try:
        from environment.runner import train
        train(Config(**vars(cli.parse_args())))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        cli.error(str(error))
