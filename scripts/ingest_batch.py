"""
scripts/ingest_batch.py — CLI for batch-ingesting LAZ files into Pixeltable.

Usage:
    python scripts/ingest_batch.py /path/to/data/*.laz --project-id my-project --site-prefix boulder

Options:
    --project-id     Pixeltable project ID tag
    --site-prefix    Prefix for auto-generated site names
    --crs            CRS string (default: EPSG:4326)
    --dry-run        List files without ingesting
"""
from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="Batch ingest LAZ/LAS files into Pixeltable.")
console = Console()


@app.command()
def main(
    paths: list[Path] = typer.Argument(..., help="LAZ/LAS file paths or glob patterns"),
    project_id: str = typer.Option("", "--project-id", "-p"),
    site_prefix: str = typer.Option("", "--site-prefix", "-s"),
    crs: str = typer.Option("EPSG:4326", "--crs"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    from src.functions import ingest_pointcloud

    files = [p for p in paths if p.is_file() and p.suffix.lower() in (".laz", ".las")]
    if not files:
        console.print("[yellow]No LAZ/LAS files found.[/yellow]")
        raise typer.Exit(1)

    table = Table(title=f"Ingesting {len(files)} file(s)")
    table.add_column("File", style="cyan")
    table.add_column("Site Name")
    table.add_column("Status")

    for f in files:
        site = f"{site_prefix}-{f.stem}" if site_prefix else f.stem
        if dry_run:
            table.add_row(str(f), site, "[dim]DRY RUN[/dim]")
            continue
        try:
            ingest_pointcloud(str(f), site_name=site, project_id=project_id, crs=crs)
            table.add_row(str(f), site, "[green]✔[/green]")
        except Exception as exc:
            table.add_row(str(f), site, f"[red]✗ {exc}[/red]")

    console.print(table)


if __name__ == "__main__":
    app()
