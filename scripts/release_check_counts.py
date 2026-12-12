"""Read public GitHub asset counters. Compare snapshots to estimate check traffic."""
import json
from datetime import datetime, timezone
from urllib.request import Request, urlopen


def main():
    print('Snapshot UTC:', datetime.now(timezone.utc).isoformat(timespec='seconds'))
    print('Release\tAsset ID\tlatest.json downloads (not unique users)')
    url = 'https://api.github.com/repos/EllisMorrow/Caelune/releases?per_page=100'
    with urlopen(Request(url, headers={'User-Agent': 'Caelune-ReleaseStats'}), timeout=12) as response:
        releases = json.load(response)
    for release in releases:
        if release['draft'] or release['prerelease']:
            continue
        asset = next((a for a in release['assets'] if a['name'] == 'latest.json'), None)
        if asset:
            print(release['tag_name'], asset['id'], asset['download_count'], sep='\t')
        else:
            print(release['tag_name'], '-', 'no manifest', sep='\t')


if __name__ == '__main__':
    main()
