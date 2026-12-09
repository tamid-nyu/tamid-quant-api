"""Give a member a random temporary password that must be changed at first sign-in.

Usage: DATABASE_URL=... python scripts/set_temp_password.py <email>
Stores only the scrypt hash. Prints the plaintext once to stdout and nowhere else.
The member must already have a members row (they signed in once by code).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import auth  # noqa: E402


def main(argv):
    if len(argv) != 2:
        print('usage: set_temp_password.py <email>', file=sys.stderr)
        return 2
    try:
        password = auth.set_temp_password(argv[1])
    except LookupError as e:
        print(str(e), file=sys.stderr)
        return 1
    print(password)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
