"""Atomic per-shard publication and independently checked P-prefix recovery."""
import fcntl
import json
import os
from pathlib import Path
import tempfile
from .strategy_cards import inputs


def run(output, stem, intent, produce, check, encode):
    output = Path(output)
    destination = output / stem
    with (output / (stem + '.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if destination.exists():
            data = json.loads((destination / 'partial.json').read_text())
            if any(data[k] != v for k, v in intent.items()):
                raise ValueError('Existing shard identity differs')
            if encode(check(data['producer'], destination / 'evidence.jsonl')) != data['reader']:
                raise ValueError('Existing shard reader differs')
            return 'rechecked'
        recoverable = []
        for candidate in output.glob('.pending-' + stem + '-*'):
            if (candidate / 'intent.json').is_file():
                if json.loads((candidate / 'intent.json').read_text()) != intent:
                    raise ValueError('Pending shard has a different identity')
                if (candidate / 'producer.json').is_file() and (candidate / 'evidence.jsonl').is_file():
                    recoverable.append(candidate)
        if len(recoverable) > 1:
            raise ValueError('Multiple completed producer prefixes require review')
        temporary = recoverable[0] if recoverable else Path(tempfile.mkdtemp(prefix='.pending-' + stem + '-', dir=output))
        inputs.write(temporary / 'intent.json', intent)
        evidence = temporary / 'evidence.jsonl'
        if (temporary / 'producer.json').is_file():
            produced = json.loads((temporary / 'producer.json').read_text())
        else:
            produced = produce(evidence)
            inputs.write(temporary / 'producer.json', encode(produced))
        readback = check(produced, evidence)
        inputs.write(temporary / 'partial.json', {**intent, 'producer': encode(produced), 'reader': encode(readback)})
        os.rename(temporary, destination)
        fd = os.open(output, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return 'recovered' if recoverable else 'produced'
