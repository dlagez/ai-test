import os

from dotenv import load_dotenv
from rich import print


def main() -> None:
    load_dotenv()
    print("[bold green]AI test sandbox is ready.[/bold green]")

    keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"]
    for key in keys:
        configured = bool(os.getenv(key))
        status = "[green]set[/green]" if configured else "[yellow]missing[/yellow]"
        print(f"- {key}: {status}")


if __name__ == "__main__":
    main()
