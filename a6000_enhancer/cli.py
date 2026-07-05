"""Command-line interface."""
from __future__ import annotations
from pathlib import Path
import click
from a6000_enhancer import __version__
from a6000_enhancer.pipeline import process_batch
from a6000_enhancer.presets import list_presets
from a6000_enhancer.raw_io import discover_images

@click.group(invoke_without_command=True)
@click.option("--gui", is_flag=True)
@click.pass_context
def main(ctx, gui):
    if gui:
        from a6000_enhancer.gui import run_gui
        run_gui()
        ctx.exit(0)
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())

@main.command("process")
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "output_dir", type=click.Path(path_type=Path), default=None)
@click.option("-p", "--preset", "preset_name", default="ethereal_glow")
@click.option("--no-preview", is_flag=True)
def process_cmd(input_path, output_dir, preset_name, no_preview):
    images = discover_images(input_path)
    if output_dir is None:
        base = input_path if input_path.is_dir() else input_path.parent
        output_dir = base / "output"
    for r in process_batch(images, output_dir, preset_name, write_preview=not no_preview):
        click.echo(f"  {r.input_path.name} -> {r.tiff_path.name}")

@main.command("presets")
def presets_cmd():
    for name in list_presets():
        click.echo(f"  {name}")

@main.command("version")
def version_cmd():
    click.echo(f"a6000-enhancer {__version__}")
