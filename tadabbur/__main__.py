"""Command line: python -m tadabbur search "I feel overwhelmed"."""

import argparse
import sys
import textwrap

from tadabbur.emotions import EMOTIONS, verse_for
from tadabbur.reflection import reflect
from tadabbur.search import VerseSearch, load_encoder
from tadabbur.verses import load_verses


def show(match) -> None:
    print(f"\n{match.reference}, similarity {match.score:.2f}")
    print(textwrap.fill(match.text, 88, initial_indent="  ", subsequent_indent="  "))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tadabbur", description="Find Qur'anic verses by meaning.")
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="find the verses closest to a text")
    search.add_argument("text")
    search.add_argument("-n", "--number", type=int, default=5)
    feel = commands.add_parser("feel", help="get a verse for an emotion")
    feel.add_argument("emotion", choices=EMOTIONS)
    for command in (search, feel):
        command.add_argument(
            "--reflect", action="store_true", help="add a reflection by Gemini; sends it your text"
        )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles often use another encoding.

    engine = VerseSearch(load_verses(), load_encoder())
    try:
        if args.command == "search":
            feeling, matches = args.text, engine.search(args.text, args.number)
        else:
            feeling, matches = f"I feel {args.emotion}", [verse_for(args.emotion, engine)]
        for match in matches:
            show(match)
        if args.reflect:
            print("\nReflection (written by Gemini):")
            print(textwrap.fill(reflect(feeling, matches[0]), 88, initial_indent="  ", subsequent_indent="  "))
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
