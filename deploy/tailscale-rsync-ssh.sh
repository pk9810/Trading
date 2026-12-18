#!/usr/bin/env bash
set -Eeuo pipefail

# rsync invokes its remote-shell command with OpenSSH's "-l user" syntax.
# tailscale ssh instead accepts user@host, so translate only that login prefix
# and pass the remote rsync command through without shell re-evaluation.
login=
while (($#)); do
  case $1 in
    -l)
      (($# >= 2)) || {
        echo "tailscale rsync SSH: -l requires a username" >&2
        exit 2
      }
      login=$2
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "tailscale rsync SSH: unsupported option: $1" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

(($#)) || {
  echo "tailscale rsync SSH: destination host is required" >&2
  exit 2
}
host=$1
shift
destination=$host
if [[ -n $login ]]; then
  destination="$login@$host"
fi

exec tailscale ssh "$destination" "$@"
