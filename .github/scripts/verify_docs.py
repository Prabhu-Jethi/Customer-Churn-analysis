import pathlib
import re
import sys


def verify_repo_docs(repo_root: pathlib.Path) -> int:
    doc_files = [
        repo_root / "README.md",
        repo_root / "USE_CASE.md",
        repo_root / "TECH_STACK.md",
        repo_root / "churn-frontend" / "README.md",
        *sorted((repo_root / "docs").glob("*.md")),
    ]

    broken: list[tuple[str, str]] = []
    checked_links = 0

    for doc_file in doc_files:
        text = doc_file.read_text(encoding="utf-8")
        md_targets = re.findall(r"\[[^\]]*\]\((?!https?://|#|mailto:)([^)#]+)", text)
        img_targets = re.findall(r'src="(?!https?://)([^"]+)"', text)
        for target in md_targets + img_targets:
            checked_links += 1
            resolved = (doc_file.parent / target).resolve()
            if not resolved.exists():
                broken.append((str(doc_file.relative_to(repo_root)), target))

    if broken:
        for src, missing in broken:
            print(f"[BROKEN] {src} -> {missing}", file=sys.stderr)
        return 1

    print(f"[DOCS PASS] Verified {len(doc_files)} files and {checked_links} relative links/images.")
    return 0


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parents[2]
    sys.exit(verify_repo_docs(root))
