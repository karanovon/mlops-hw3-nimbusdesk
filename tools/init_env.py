import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / ".env"
    source = path if path.exists() else ROOT / ".env.example"
    lines = source.read_text(encoding="utf-8").splitlines()

    for user in ("ALICE", "ANTON", "OLGA", "BORIS"):
        key = f"TOKEN_{user}"
        positions = [
            index
            for index, line in enumerate(lines)
            if line.strip().startswith(f"{key}=")
        ]
        if positions:
            index = positions[-1]
            value = lines[index].split("=", 1)[1].strip()
            if value.strip("'\""):
                continue
            lines[index] = f"{key}={secrets.token_urlsafe(32)}"
        else:
            lines.append(f"{key}={secrets.token_urlsafe(32)}")

    content = "\n".join(lines) + "\n"
    if not path.exists() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8")
    path.chmod(0o600)
    print("Local configuration ready; secret values were not printed.")


if __name__ == "__main__":
    main()
