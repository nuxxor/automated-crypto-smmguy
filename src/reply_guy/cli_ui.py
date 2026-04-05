"""
Reply Guy CLI UI - Rich terminal interface.

Beautiful, interactive terminal UI for Reply Guy sessions.
"""

import asyncio
import sys
from datetime import datetime
from typing import Optional

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich.layout import Layout
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from .session import ReplyGuySession, SessionState
from .batch_poller import FreshTweet


class ReplyGuyUI:
    """
    Rich terminal UI for Reply Guy.

    Shows:
    - Session status
    - Live tweet opportunities
    - Reply suggestions
    - Quick actions
    """

    def __init__(self, session: ReplyGuySession):
        self.session = session
        self.console = Console() if RICH_AVAILABLE else None

        # Current opportunity being displayed
        self.current_opportunity: Optional[dict] = None

        # Queue of opportunities
        self.opportunity_queue: asyncio.Queue = asyncio.Queue()

        # Stats for display
        self.last_refresh = datetime.now()

    def print_header(self):
        """Print session header."""
        if not RICH_AVAILABLE:
            print("\n" + "=" * 60)
            print("  REPLY GUY - Session Active")
            print("=" * 60)
            return

        header = Panel(
            Text("REPLY GUY", style="bold white", justify="center"),
            subtitle="[dim]Press Ctrl+C to stop[/dim]",
            style="blue",
            box=box.DOUBLE,
        )
        self.console.print(header)

    def print_startup(self, tier_counts: dict):
        """Print startup information."""
        total = sum(tier_counts.values())

        if not RICH_AVAILABLE:
            print(f"\nMonitoring {total} VIP accounts")
            print(f"  Tier 1: {tier_counts.get('tier_1', 0)} accounts (high priority)")
            print(f"  Tier 2: {tier_counts.get('tier_2', 0)} accounts (medium priority)")
            print(f"  Tier 3: {tier_counts.get('tier_3', 0)} accounts (standard)")
            print("\nWaiting for fresh tweets...\n")
            return

        table = Table(show_header=False, box=box.SIMPLE)
        table.add_column("Label", style="dim")
        table.add_column("Value", style="bold")

        table.add_row("Total VIPs", str(total))
        table.add_row("Tier 1 (1M+)", f"{tier_counts.get('tier_1', 0)} accounts")
        table.add_row("Tier 2 (100K-1M)", f"{tier_counts.get('tier_2', 0)} accounts")
        table.add_row("Tier 3 (10K-100K)", f"{tier_counts.get('tier_3', 0)} accounts")

        self.console.print(Panel(table, title="[green]Monitoring Active[/green]", border_style="green"))
        self.console.print("\n[dim]Waiting for fresh tweets...[/dim]\n")

    def print_opportunity(
        self,
        fresh_tweet: FreshTweet,
        score: float,
        suggested_reply: str,
        opportunity_num: int,
    ):
        """Print a new opportunity."""
        tweet = fresh_tweet.tweet
        tier = fresh_tweet.author_tier
        followers = fresh_tweet.author_followers

        # Tier badge
        if tier == 1:
            tier_badge = "[red]TIER 1[/red]" if RICH_AVAILABLE else "[TIER 1]"
            tier_text = "TIER 1"
        elif tier == 2:
            tier_badge = "[yellow]TIER 2[/yellow]" if RICH_AVAILABLE else "[TIER 2]"
            tier_text = "TIER 2"
        else:
            tier_badge = "[blue]TIER 3[/blue]" if RICH_AVAILABLE else "[TIER 3]"
            tier_text = "TIER 3"

        # Format followers
        if followers >= 1_000_000:
            followers_str = f"{followers / 1_000_000:.1f}M"
        elif followers >= 1_000:
            followers_str = f"{followers / 1_000:.0f}K"
        else:
            followers_str = str(followers)

        # Score indicator
        if score >= 0.8:
            score_style = "bold green"
            score_label = "HIGH"
        elif score >= 0.6:
            score_style = "yellow"
            score_label = "MEDIUM"
        else:
            score_style = "dim"
            score_label = "LOW"

        now = datetime.now().strftime("%H:%M:%S")

        if not RICH_AVAILABLE:
            print("\n" + "=" * 70)
            print(f"  NEW OPPORTUNITY #{opportunity_num} - Score: {score:.0%} ({score_label})  {now}")
            print("=" * 70)
            print(f"\n  @{tweet.author_username} ({followers_str} followers) - {tier_text}")
            print(f"\n  \"{tweet.text[:200]}{'...' if len(tweet.text) > 200 else ''}\"")
            print(f"\n  Engagement: {tweet.likes} likes | {tweet.retweets} RTs | {tweet.replies} replies")
            print("\n  SUGGESTED REPLY:")
            print("  " + "-" * 50)
            for line in suggested_reply.split("\n"):
                print(f"  {line}")
            print("  " + "-" * 50)
            print("\n  [C]opy | [S]kip | [R]egenerate | [O]pen tweet")
            return

        # Rich output
        self.console.print()

        # Tweet panel
        tweet_text = tweet.text[:280] + ("..." if len(tweet.text) > 280 else "")

        tweet_content = Text()
        tweet_content.append(f"@{tweet.author_username}", style="bold cyan")
        tweet_content.append(f" ({followers_str} followers) ", style="dim")
        tweet_content.append(tier_badge)
        tweet_content.append("\n\n")
        tweet_content.append(f'"{tweet_text}"', style="italic")
        tweet_content.append("\n\n")
        tweet_content.append(f"{tweet.likes:,} likes", style="red")
        tweet_content.append(" | ")
        tweet_content.append(f"{tweet.retweets:,} RTs", style="green")
        tweet_content.append(" | ")
        tweet_content.append(f"{tweet.replies:,} replies", style="blue")

        score_text = f"Score: {score:.0%}"
        self.console.print(Panel(
            tweet_content,
            title=f"[bold]NEW OPPORTUNITY #{opportunity_num}[/bold] [{score_style}]{score_text}[/{score_style}]",
            subtitle=f"[dim]{now}[/dim]",
            border_style="green" if score >= 0.7 else "yellow",
        ))

        # Reply suggestion panel
        reply_content = Text(suggested_reply, style="white")

        self.console.print(Panel(
            reply_content,
            title="[bold blue]SUGGESTED REPLY[/bold blue]",
            border_style="blue",
        ))

        # Actions
        self.console.print(
            "\n  [bold][C][/bold]opy reply  |  "
            "[bold][S][/bold]kip  |  "
            "[bold][R][/bold]egenerate  |  "
            "[bold][O][/bold]pen tweet\n",
            style="dim",
        )

    def print_status_update(self, stats: dict, poll_status: dict):
        """Print periodic status update."""
        duration = stats.get("duration", "0s")
        tweets = stats.get("tweets_found", 0)
        replies = stats.get("replies_generated", 0)

        if not RICH_AVAILABLE:
            print(f"\r  Running: {duration} | Tweets: {tweets} | Replies: {replies}", end="")
            return

        status_parts = [
            f"[bold]Running:[/bold] {duration}",
            f"[bold]Tweets:[/bold] {tweets}",
            f"[bold]Replies:[/bold] {replies}",
        ]

        # Add next poll times
        for tier in [1, 2, 3]:
            tier_data = poll_status.get(f"tier_{tier}", {})
            if tier_data.get("enabled"):
                next_poll = tier_data.get("next_poll_in_seconds", 0)
                if next_poll > 0:
                    status_parts.append(f"[dim]T{tier}: {next_poll}s[/dim]")

        self.console.print(" | ".join(status_parts), end="\r")

    def print_session_end(self, stats: dict):
        """Print session end summary."""
        if not RICH_AVAILABLE:
            print("\n\n" + "=" * 60)
            print("  SESSION ENDED")
            print("=" * 60)
            print(f"\n  Duration: {stats.get('duration', 'N/A')}")
            print(f"  Tweets found: {stats.get('tweets_found', 0)}")
            print(f"  Replies generated: {stats.get('replies_generated', 0)}")
            print(f"  Replies skipped: {stats.get('replies_skipped', 0)}")
            if stats.get('best_tweet_author'):
                print(f"\n  Best opportunity: @{stats['best_tweet_author']} (score: {stats.get('best_tweet_score', 0):.0%})")
            print()
            return

        table = Table(show_header=False, box=box.SIMPLE)
        table.add_column("Metric", style="dim")
        table.add_column("Value", style="bold")

        table.add_row("Duration", stats.get("duration", "N/A"))
        table.add_row("Tweets Found", str(stats.get("tweets_found", 0)))
        table.add_row("Replies Generated", str(stats.get("replies_generated", 0)))
        table.add_row("Replies Skipped", str(stats.get("replies_skipped", 0)))

        if stats.get("best_tweet_author"):
            table.add_row(
                "Best Opportunity",
                f"@{stats['best_tweet_author']} ({stats.get('best_tweet_score', 0):.0%})"
            )

        self.console.print()
        self.console.print(Panel(
            table,
            title="[bold]SESSION ENDED[/bold]",
            border_style="blue",
        ))

    def print_error(self, message: str):
        """Print error message."""
        if not RICH_AVAILABLE:
            print(f"\n  ERROR: {message}")
            return

        self.console.print(f"\n[red]ERROR:[/red] {message}")

    def print_info(self, message: str):
        """Print info message."""
        if not RICH_AVAILABLE:
            print(f"\n  INFO: {message}")
            return

        self.console.print(f"[blue]INFO:[/blue] {message}")

    def copy_to_clipboard(self, text: str) -> bool:
        """Copy text to clipboard."""
        try:
            import pyperclip
            pyperclip.copy(text)
            return True
        except ImportError:
            # Fallback for Linux
            try:
                import subprocess
                process = subprocess.Popen(
                    ['xclip', '-selection', 'clipboard'],
                    stdin=subprocess.PIPE,
                )
                process.communicate(text.encode('utf-8'))
                return True
            except Exception:
                pass

            # Fallback for macOS
            try:
                import subprocess
                process = subprocess.Popen(
                    ['pbcopy'],
                    stdin=subprocess.PIPE,
                )
                process.communicate(text.encode('utf-8'))
                return True
            except Exception:
                pass

        return False


class SimpleUI:
    """Simple fallback UI without rich library."""

    def __init__(self, session: ReplyGuySession):
        self.session = session
        self.opportunity_count = 0

    def print_header(self):
        print("\n" + "=" * 60)
        print("  REPLY GUY - Session Active")
        print("  Press Ctrl+C to stop")
        print("=" * 60 + "\n")

    def print_opportunity(self, fresh_tweet: FreshTweet, score: float, reply: str):
        self.opportunity_count += 1
        tweet = fresh_tweet.tweet

        print("\n" + "-" * 60)
        print(f"  OPPORTUNITY #{self.opportunity_count} | Score: {score:.0%}")
        print("-" * 60)
        print(f"  @{tweet.author_username} ({fresh_tweet.author_followers:,} followers)")
        print(f"  \"{tweet.text[:150]}...\"")
        print()
        print("  REPLY:")
        print(f"  {reply}")
        print("-" * 60)

    def print_status(self, duration: str, tweets: int, replies: int):
        print(f"\r  {duration} | Tweets: {tweets} | Replies: {replies}", end="", flush=True)
