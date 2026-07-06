"""Command-line interface."""

from __future__ import annotations

from pathlib import Path

import click

from a6000_enhancer import __version__
from a6000_enhancer.pipeline import DevelopOptions, process_batch
from a6000_enhancer.presets import all_presets, get_preset, list_presets, save_preset_file
from a6000_enhancer.raw_io import discover_images


@click.group(invoke_without_command=True)
@click.option("--gui", is_flag=True, help="Launch the desktop GUI.")
@click.pass_context
def main(ctx: click.Context, gui: bool) -> None:
    """Sony a6000 pre-Lightroom photo enhancer."""
    if gui:
        from a6000_enhancer.gui import run_gui

        run_gui()
        ctx.exit(0)
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@main.command("process")
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: ./output next to input folder).",
)
@click.option(
    "-p",
    "--preset",
    "preset_name",
    default="ethereal_glow",
    show_default=True,
    help="Built-in or custom preset name.",
)
@click.option(
    "--preset-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Use a custom JSON preset file instead of --preset.",
)
@click.option(
    "--strength",
    type=click.FloatRange(0.0, 1.0),
    default=1.0,
    show_default=True,
    help="Global effect strength (0=minimal, 1=full).",
)
@click.option("--no-denoise", is_flag=True, help="Disable ISO-aware denoise.")
@click.option(
    "--denoise-strength",
    type=click.FloatRange(0.0, 1.0),
    default=None,
    help="Manual denoise strength (overrides ISO auto).",
)
@click.option("--no-preview", is_flag=True, help="Skip JPEG preview export.")
@click.option("--xmp", "write_xmp", is_flag=True, help="Write Lightroom XMP sidecar notes.")
def process_cmd(
    input_path: Path,
    output_dir: Path | None,
    preset_name: str,
    preset_file: Path | None,
    strength: float,
    no_denoise: bool,
    denoise_strength: float | None,
    no_preview: bool,
    write_xmp: bool,
) -> None:
    """Process one image or all images in a folder."""
    images = discover_images(input_path)
    if output_dir is None:
        base = input_path if input_path.is_dir() else input_path.parent
        output_dir = base / "output"

    if preset_file:
        label = preset_file.stem
    else:
        preset = get_preset(preset_name)
        label = preset_name
        click.echo(f"Preset: {preset_name} — {preset['description']}")

    click.echo(f"Strength: {strength:.0%} | Denoise: {'off' if no_denoise else 'on'}")
    click.echo(f"Processing {len(images)} image(s) → {output_dir}")

    options = DevelopOptions(
        strength=strength,
        denoise=not no_denoise,
        denoise_strength=denoise_strength,
        write_preview=not no_preview,
        write_xmp=write_xmp,
    )
    results = process_batch(
        images,
        output_dir,
        preset_name=None if preset_file else preset_name,
        preset_file=preset_file,
        options=options,
    )

    for result in results:
        iso = result.metadata.iso or "?"
        click.echo(f"  ✓ {result.input_path.name} (ISO {iso}) → {result.tiff_path.name}")
    click.echo("Done. Import the .tif files into Lightroom for final polish.")


@main.command("presets")
def presets_cmd() -> None:
    """List available develop presets."""
    for name in list_presets():
        click.echo(f"  {name:16}  {all_presets()[name]['description']}")


@main.command("export-preset")
@click.argument("preset_name")
@click.option("-o", "--output", "output_path", type=click.Path(path_type=Path), required=True)
def export_preset_cmd(preset_name: str, output_path: Path) -> None:
    """Export a built-in preset to JSON for editing."""
    preset = get_preset(preset_name)
    preset["name"] = preset_name
    save_preset_file(preset, output_path)
    click.echo(f"Exported '{preset_name}' → {output_path}")


@main.command("version")
def version_cmd() -> None:
    click.echo(f"a6000-enhancer {__version__}")


if __name__ == "__main__":
    main()
