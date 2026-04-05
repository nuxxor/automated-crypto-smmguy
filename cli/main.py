#!/usr/bin/env python3
"""
SMM CLI - Tweet Generation Command Line Interface

Usage:
    smm generate aave --topic tvl_update --tone bullish
    smm batch eigenlayer --count 5
    smm context uniswap
    smm list-topics
    smm list-tones

Examples:
    # Generate a single tweet about Aave's TVL
    smm generate aave --topic tvl_update

    # Generate 5 tweets about EigenLayer
    smm batch eigenlayer --count 5 --output tweets.json

    # Preview context data for a project
    smm context uniswap

    # Generate with custom context (skip API calls)
    smm generate "MyProject" --custom-context "TVL: $100M, New feature launched" --skip-data
"""

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import print as rprint

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.tweet_pipeline import (
    TweetPipeline,
    TweetTopic,
    TweetTone,
    GeneratedTweet,
    ProjectContext,
)
from src.data.project_resolver import ProjectResolver
from src.ops.launch import build_review_record, review_records_to_markdown, serialize_tweet

# Initialize CLI app
app = typer.Typer(
    name="smm",
    help="Social Media Manager CLI - Generate data-grounded crypto tweets",
    add_completion=False,
)
console = Console()


# =============================================================================
# Helper Functions
# =============================================================================

def get_topics() -> list[str]:
    """Get all available tweet topics."""
    return [t.value for t in TweetTopic]


def get_tones() -> list[str]:
    """Get all available tweet tones."""
    return [t.value for t in TweetTone]


def format_tweet_output(tweet: GeneratedTweet, index: int = 0, show_meta: bool = True) -> Panel:
    """Format a tweet for display."""
    content = tweet.text

    if show_meta:
        # Handle both enum and string values for topic/tone
        topic_val = tweet.topic.value if hasattr(tweet.topic, 'value') else tweet.topic
        tone_val = tweet.tone.value if hasattr(tweet.tone, 'value') else tweet.tone
        meta_lines = [
            f"[dim]Topic: {topic_val} | Tone: {tone_val}[/dim]",
            f"[dim]Chars: {tweet.char_count}/280 | Attempts: {tweet.regeneration_attempts}[/dim]",
        ]
        if tweet.has_non_latin:
            meta_lines.append("[yellow]Warning: Contains non-Latin characters[/yellow]")
        content = f"{content}\n\n" + "\n".join(meta_lines)

    title = f"Tweet {index + 1}" if index >= 0 else "Generated Tweet"
    return Panel(content, title=title, border_style="cyan")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


async def run_generate(
    project: str,
    topic: str,
    tone: str,
    custom_context: Optional[str],
    skip_data: bool,
    model_path: Optional[str],
    editorial_rewrite: bool,
) -> GeneratedTweet:
    """Run the generate pipeline."""
    pipeline = TweetPipeline(
        model_path=model_path,
        use_local_model=True,
        editorial_rewrite=editorial_rewrite,
    )
    return await pipeline.generate(
        project=project,
        topic=topic,
        tone=tone,
        custom_context=custom_context,
        skip_data_collection=skip_data,
    )


async def run_batch(
    project: str,
    count: int,
    topics: list[str],
    tone: str,
    model_path: Optional[str],
    editorial_rewrite: bool,
) -> list[GeneratedTweet]:
    """Run the batch generation pipeline."""
    pipeline = TweetPipeline(
        model_path=model_path,
        use_local_model=True,
        editorial_rewrite=editorial_rewrite,
    )
    return await pipeline.generate_batch(
        project=project,
        count=count,
        topics=topics,
        tone=tone,
    )


async def run_context(project: str) -> ProjectContext | None:
    """Gather context for a project."""
    pipeline = TweetPipeline()
    return await pipeline._gather_context(project)


# =============================================================================
# CLI Commands
# =============================================================================

@app.command()
def generate(
    project: str = typer.Argument(..., help="Project name or symbol (e.g., aave, uniswap)"),
    topic: str = typer.Option(
        "general",
        "--topic", "-t",
        help="Tweet topic/angle",
    ),
    tone: str = typer.Option(
        "neutral",
        "--tone", "-T",
        help="Tweet tone/style",
    ),
    custom_context: Optional[str] = typer.Option(
        None,
        "--custom-context", "-c",
        help="Additional context to include",
    ),
    skip_data: bool = typer.Option(
        False,
        "--skip-data", "-s",
        help="Skip API data collection (use with --custom-context)",
    ),
    model_path: Optional[str] = typer.Option(
        None,
        "--model-path", "-m",
        help="Path to fine-tuned model (default: models/smm-qwen32b-lora/final)",
    ),
    editorial_rewrite: bool = typer.Option(
        False,
        "--editorial-rewrite",
        help="Run a second pass that rewrites passing drafts to sound more human and edited",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Save tweet to JSON file",
    ),
    trace_output: Optional[Path] = typer.Option(
        None,
        "--trace-output",
        help="Save full generation trace JSON including context and quality metadata",
    ),
    review_output: Optional[Path] = typer.Option(
        None,
        "--review-output",
        help="Save a pending-review JSON record for manual approval workflows",
    ),
    raw: bool = typer.Option(
        False,
        "--raw", "-r",
        help="Output raw tweet text only (for piping)",
    ),
):
    """
    Generate a single tweet for a crypto project.

    Fetches real-time data from DefiLlama, CoinMarketCap, and Brave Search,
    then generates a data-grounded tweet using the fine-tuned model.

    Examples:
        smm generate aave --topic tvl_update --tone bullish
        smm generate eigenlayer --topic news
        smm generate "MyProject" -c "TVL: $100M" --skip-data
    """
    # Validate topic and tone
    valid_topics = get_topics()
    valid_tones = get_tones()

    if topic not in valid_topics:
        console.print(f"[red]Invalid topic: {topic}[/red]")
        console.print(f"Valid topics: {', '.join(valid_topics)}")
        raise typer.Exit(1)

    if tone not in valid_tones:
        console.print(f"[red]Invalid tone: {tone}[/red]")
        console.print(f"Valid tones: {', '.join(valid_tones)}")
        raise typer.Exit(1)

    if skip_data and not custom_context:
        console.print("[yellow]Warning: --skip-data without --custom-context may produce generic tweets[/yellow]")

    # Generate tweet
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        if not skip_data:
            progress.add_task(description=f"Gathering context for {project}...", total=None)
        else:
            progress.add_task(description="Generating tweet...", total=None)

        try:
            tweet = asyncio.run(run_generate(
                project=project,
                topic=topic,
                tone=tone,
                custom_context=custom_context,
                skip_data=skip_data,
                model_path=model_path,
                editorial_rewrite=editorial_rewrite,
            ))
        except ValueError as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)
        except Exception as e:
            console.print(f"[red]Generation failed: {e}[/red]")
            raise typer.Exit(1)

    # Output
    if raw:
        print(tweet.text)
    else:
        console.print()
        console.print(format_tweet_output(tweet, index=-1))
        console.print()

    # Save to file
    if output:
        write_json(output, serialize_tweet(tweet, include_trace=False))
        console.print(f"[green]Saved to {output}[/green]")
    if trace_output:
        write_json(trace_output, serialize_tweet(tweet, include_trace=True))
        console.print(f"[green]Saved trace to {trace_output}[/green]")
    if review_output:
        write_json(review_output, build_review_record(tweet))
        console.print(f"[green]Saved review record to {review_output}[/green]")


@app.command()
def batch(
    project: str = typer.Argument(..., help="Project name or symbol"),
    count: int = typer.Option(
        5,
        "--count", "-n",
        help="Number of tweets to generate",
        min=1,
        max=20,
    ),
    topics: Optional[str] = typer.Option(
        None,
        "--topics", "-t",
        help="Comma-separated list of topics to cycle through",
    ),
    tone: str = typer.Option(
        "neutral",
        "--tone", "-T",
        help="Tweet tone/style for all tweets",
    ),
    model_path: Optional[str] = typer.Option(
        None,
        "--model-path", "-m",
        help="Path to fine-tuned model",
    ),
    editorial_rewrite: bool = typer.Option(
        False,
        "--editorial-rewrite",
        help="Run a second pass that rewrites passing drafts to sound more human and edited",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Save tweets to JSON file",
    ),
    trace_output: Optional[Path] = typer.Option(
        None,
        "--trace-output",
        help="Save full batch trace JSON including context and quality metadata",
    ),
    review_output: Optional[Path] = typer.Option(
        None,
        "--review-output",
        help="Save batch review queue as JSONL",
    ),
    review_markdown: Optional[Path] = typer.Option(
        None,
        "--review-markdown",
        help="Save batch review queue as a markdown sheet",
    ),
    raw: bool = typer.Option(
        False,
        "--raw", "-r",
        help="Output raw tweet texts only (one per line)",
    ),
):
    """
    Generate multiple tweets for a project.

    Gathers context once and generates multiple tweets with different topics.

    Examples:
        smm batch eigenlayer --count 5
        smm batch aave -n 10 --topics tvl_update,price_action,news
        smm batch uniswap -n 3 -o tweets.json
    """
    # Parse topics
    topic_list = topics.split(",") if topics else None
    if topic_list:
        valid_topics = get_topics()
        for t in topic_list:
            if t.strip() not in valid_topics:
                console.print(f"[red]Invalid topic: {t}[/red]")
                console.print(f"Valid topics: {', '.join(valid_topics)}")
                raise typer.Exit(1)
        topic_list = [t.strip() for t in topic_list]

    # Validate tone
    if tone not in get_tones():
        console.print(f"[red]Invalid tone: {tone}[/red]")
        console.print(f"Valid tones: {', '.join(get_tones())}")
        raise typer.Exit(1)

    # Generate tweets
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task(description=f"Generating {count} tweets for {project}...", total=None)

        try:
            tweets = asyncio.run(run_batch(
                project=project,
                count=count,
                topics=topic_list or get_topics()[:5],
                tone=tone,
                model_path=model_path,
                editorial_rewrite=editorial_rewrite,
            ))
        except ValueError as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)
        except Exception as e:
            console.print(f"[red]Batch generation failed: {e}[/red]")
            raise typer.Exit(1)

    # Output
    if raw:
        for tweet in tweets:
            print(tweet.text)
            print()
    else:
        console.print()
        console.print(f"[bold green]Generated {len(tweets)} tweets for {project}[/bold green]")
        console.print()
        for i, tweet in enumerate(tweets):
            console.print(format_tweet_output(tweet, index=i))
            console.print()

    # Save to file
    if output:
        tweets_data = {
            "project": project,
            "count": len(tweets),
            "generated_at": datetime.now().isoformat(),
            "tweets": [serialize_tweet(t, include_trace=False) for t in tweets],
        }
        write_json(output, tweets_data)
        console.print(f"[green]Saved {len(tweets)} tweets to {output}[/green]")
    if trace_output:
        trace_payload = {
            "project": project,
            "count": len(tweets),
            "generated_at": datetime.now().isoformat(),
            "tweets": [serialize_tweet(t, include_trace=True) for t in tweets],
        }
        write_json(trace_output, trace_payload)
        console.print(f"[green]Saved batch trace to {trace_output}[/green]")
    if review_output or review_markdown:
        review_records = [
            build_review_record(tweet, record_id=f"{project.lower().replace(' ', '_')}_{index + 1}")
            for index, tweet in enumerate(tweets)
        ]
        if review_output:
            write_jsonl(review_output, review_records)
            console.print(f"[green]Saved batch review queue to {review_output}[/green]")
        if review_markdown:
            review_markdown.write_text(review_records_to_markdown(review_records))
            console.print(f"[green]Saved batch review markdown to {review_markdown}[/green]")


@app.command()
def context(
    project: str = typer.Argument(..., help="Project name or symbol"),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Save context to JSON file",
    ),
    raw: bool = typer.Option(
        False,
        "--raw", "-r",
        help="Output raw context string (LLM format)",
    ),
):
    """
    Preview the data context gathered for a project.

    Shows what data will be available to the LLM when generating tweets.
    Useful for debugging or verifying data availability.

    Examples:
        smm context aave
        smm context eigenlayer --raw
        smm context uniswap -o context.json
    """
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task(description=f"Gathering context for {project}...", total=None)

        try:
            ctx = asyncio.run(run_context(project))
        except Exception as e:
            console.print(f"[red]Failed to gather context: {e}[/red]")
            raise typer.Exit(1)

    if not ctx:
        console.print(f"[red]Could not resolve project: {project}[/red]")
        raise typer.Exit(1)

    # Output
    if raw:
        print(ctx.format_for_llm())
    else:
        console.print()

        # Project Info
        table = Table(title=f"Context for {ctx.project.name}", show_header=True)
        table.add_column("Field", style="cyan")
        table.add_column("Value", style="white")

        table.add_row("Name", ctx.project.name)
        if ctx.project.symbol:
            table.add_row("Symbol", f"${ctx.project.symbol}")
        if ctx.project.category:
            table.add_row("Category", ctx.project.category)
        if ctx.project.twitter:
            table.add_row("Twitter", ctx.project.twitter)

        # Price data
        if ctx.token:
            if ctx.token.price_usd:
                price = f"${ctx.token.price_usd:,.2f}" if ctx.token.price_usd >= 1 else f"${ctx.token.price_usd:.6f}"
                table.add_row("Price", price)
            if ctx.token.price_change_24h is not None:
                change = f"{ctx.token.price_change_24h:+.2f}%"
                table.add_row("24h Change", change)
            if ctx.token.market_cap:
                mcap = f"${ctx.token.market_cap/1e9:.2f}B" if ctx.token.market_cap >= 1e9 else f"${ctx.token.market_cap/1e6:.2f}M"
                table.add_row("Market Cap", mcap)

        # TVL data
        if ctx.protocol:
            if ctx.protocol.tvl:
                tvl = f"${ctx.protocol.tvl/1e9:.2f}B" if ctx.protocol.tvl >= 1e9 else f"${ctx.protocol.tvl/1e6:.2f}M"
                table.add_row("TVL", tvl)
            if ctx.protocol.chains:
                table.add_row("Chains", ", ".join(ctx.protocol.chains[:5]))

        # Active users
        if ctx.active_users and ctx.active_users.users:
            table.add_row("Daily Active Users", f"{ctx.active_users.users:,}")

        console.print(table)

        # News
        if ctx.recent_news:
            console.print()
            news_table = Table(title="Recent News", show_header=True)
            news_table.add_column("Title", style="white", max_width=60)
            news_table.add_column("Age", style="dim")

            for news in ctx.recent_news[:5]:
                age = news.age or "N/A"
                news_table.add_row(news.title[:60], age)

            console.print(news_table)

        console.print()

    # Save to file
    if output:
        context_data = {
            "project": {
                "name": ctx.project.name,
                "symbol": ctx.project.symbol,
                "category": ctx.project.category,
                "twitter": ctx.project.twitter,
                "website": ctx.project.website,
            },
            "price_data": {
                "price_usd": ctx.token.price_usd if ctx.token else None,
                "price_change_24h": ctx.token.price_change_24h if ctx.token else None,
                "market_cap": ctx.token.market_cap if ctx.token else None,
            } if ctx.token else None,
            "defi_data": {
                "tvl": ctx.protocol.tvl if ctx.protocol else None,
                "chains": ctx.protocol.chains if ctx.protocol else None,
                "category": ctx.protocol.category if ctx.protocol else None,
            } if ctx.protocol else None,
            "active_users": ctx.active_users.users if ctx.active_users else None,
            "recent_news": [
                {"title": n.title, "url": n.url, "age": n.age}
                for n in ctx.recent_news[:5]
            ],
            "llm_context": ctx.format_for_llm(),
            "gathered_at": ctx.gathered_at.isoformat(),
        }
        output.write_text(json.dumps(context_data, indent=2, ensure_ascii=False))
        console.print(f"[green]Saved context to {output}[/green]")


@app.command("list-topics")
def list_topics():
    """List all available tweet topics."""
    console.print()
    console.print("[bold]Available Tweet Topics:[/bold]")
    console.print()

    topic_descriptions = {
        "tvl_update": "Focus on Total Value Locked changes",
        "price_action": "Focus on price movements and trading",
        "news": "Reference recent news or announcements",
        "milestone": "Highlight achievements or milestones",
        "comparison": "Compare with other protocols",
        "educational": "Explain concepts or features",
        "thread_hook": "Opening tweet for a thread",
        "engagement": "Question or call-to-action for engagement",
        "general": "General purpose tweet",
    }

    table = Table(show_header=True)
    table.add_column("Topic", style="cyan")
    table.add_column("Description", style="white")

    for topic in get_topics():
        desc = topic_descriptions.get(topic, "")
        table.add_row(topic, desc)

    console.print(table)
    console.print()


@app.command("list-tones")
def list_tones():
    """List all available tweet tones."""
    console.print()
    console.print("[bold]Available Tweet Tones:[/bold]")
    console.print()

    tone_descriptions = {
        "neutral": "Balanced, factual tone",
        "bullish": "Positive, optimistic about the project",
        "analytical": "Data-focused, objective analysis",
        "educational": "Teaching/explaining concepts",
        "witty": "Clever, humorous approach",
        "urgent": "Time-sensitive, breaking news style",
    }

    table = Table(show_header=True)
    table.add_column("Tone", style="cyan")
    table.add_column("Description", style="white")

    for tone in get_tones():
        desc = tone_descriptions.get(tone, "")
        table.add_row(tone, desc)

    console.print(table)
    console.print()


@app.command()
def version():
    """Show CLI version and model info."""
    from cli import __version__

    console.print()
    console.print(f"[bold]SMM CLI[/bold] v{__version__}")
    console.print()

    # Model info
    default_model = PROJECT_ROOT / "models" / "smm-qwen32b-lora" / "final"
    if default_model.exists():
        adapter_file = default_model / "adapter_model.safetensors"
        if adapter_file.exists():
            size_mb = adapter_file.stat().st_size / (1024 * 1024)
            console.print(f"[green]Model: smm-qwen32b-lora ({size_mb:.1f} MB)[/green]")
        else:
            console.print("[yellow]Model: Directory exists but adapter not found[/yellow]")
    else:
        console.print("[red]Model: Not found (run fine-tuning first)[/red]")

    console.print()


# =============================================================================
# Entry Point
# =============================================================================

def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
