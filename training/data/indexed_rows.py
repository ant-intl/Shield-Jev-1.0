"""Memory-bounded access to prepared decision rows and their exact token lengths."""
from collections.abc import Sequence
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np

from training.data.storage import file_identity


SCHEMA = 'shield_jev-indexed-rows-v1'


def split_files(info):
    keys = ('data', 'offsets', 'lengths')
    return keys + ('order',) if 'order' in info else keys


def cache_files(manifest_path, cache_dir):
    """Run once before distributed readers start; copy sequentially to local disk."""
    manifest_path, cache_dir = Path(manifest_path), Path(cache_dir)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Not an indexed decision dataset')
    cache_dir.mkdir(parents=True, exist_ok=True)
    for info in manifest['splits'].values():
        for key in split_files(info):
            entry = info[key]
            source, target = manifest_path.parent / entry['path'], cache_dir / entry['path']
            source_stat = source.stat()
            if source_stat.st_size != entry['bytes'] or source_stat.st_mtime_ns != entry['mtime_ns']:
                raise ValueError('Prepared dataset changed: ' + str(source))
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.resolve() == target.resolve():
                continue
            if target.exists() and target.stat().st_size == entry['bytes'] and target.stat().st_mtime_ns == entry['mtime_ns']:
                continue
            pending = target.with_name(target.name + '.partial.' + str(os.getpid()))
            shutil.copy2(source, pending)
            if pending.stat().st_size != entry['bytes']:
                raise OSError('Incomplete dataset cache: ' + str(source))
            pending.replace(target)
    target = cache_dir / manifest_path.name
    if target.resolve() != manifest_path.resolve():
        pending = target.with_name(target.name + '.partial.' + str(os.getpid()))
        shutil.copy2(manifest_path, pending)
        pending.replace(target)
    return str(target)


class IndexedRows(Sequence):
    is_indexed = True

    def __init__(self, manifest_path, split='train', cache_dir=None):
        self.path = self.manifest_path = str(Path(manifest_path).resolve())
        self.manifest = json.loads(Path(self.path).read_text())
        if self.manifest.get('schema') != SCHEMA:
            raise ValueError('Not an indexed decision dataset')
        if not self.manifest.get('ready_for_training'):
            raise ValueError('Dataset preparation reported errors or context overflow; see manifest')
        self.split = split
        self._family_verified = bool(self.manifest.get('training_family_validated'))
        if split == 'train' and not self._family_verified:
            # Older completed datasets have no row marker. An explicitly verified
            # GRC-only view supplies the prefix boundary without rewriting data.
            view_path = Path(self.path).parent / 'manifest.grc-only.json'
            if view_path.is_file() and view_path.resolve() != Path(self.path):
                view = json.loads(view_path.read_text())
                train = self.manifest['splits']['train']
                parent = {'manifest': file_identity(self.path),
                          'files': {key: file_identity(Path(self.path).parent / train[key]['path'])
                                    for key in ('data', 'offsets', 'lengths')}}
                if view.get('training_family_validated') and view.get('parent_mixed_identity') == parent:
                    expected = {'grc': self.manifest['grc_rows'], 'general': self.manifest['general_rows']}
                    if view.get('mixed_training_family_counts') != expected:
                        raise ValueError('Verified family counts differ from the mixed preparation')
                    self.manifest['training_family_counts'] = expected
                    self.manifest['training_family_validated'] = True
                    self._family_verified = True
        self.info = self.manifest['splits'][split]
        self.root = Path(cache_dir) if cache_dir else Path(self.path).parent
        for key in split_files(self.info):
            entry = self.info[key]
            path = self.root / entry['path']
            if path.stat().st_size != entry['bytes'] or path.stat().st_mtime_ns != entry['mtime_ns']:
                raise ValueError('Indexed file size changed: ' + str(path))
        self.offsets = np.memmap(self.root / self.info['offsets']['path'], dtype='<u8', mode='r')
        self._lengths = np.memmap(self.root / self.info['lengths']['path'], dtype='<u4', mode='r')
        if len(self.offsets) != self.info['rows'] or len(self._lengths) != self.info['rows']:
            raise ValueError('Index count differs from prepared row count')
        self._initial_order = None
        if 'order' in self.info:
            path = self.root / self.info['order']['path']
            order = np.load(path, mmap_mode='r', allow_pickle=False)
            if (order.shape != (self.info['rows'],) or order.dtype != np.dtype('<u4')
                    or not np.array_equal(np.sort(order), np.arange(len(order), dtype=order.dtype))):
                raise ValueError('Prepared training order must be a permutation of the physical row indices')
            self._initial_order = order
        self.order = self._initial_order if self._initial_order is not None else np.arange(self.info['rows'], dtype=np.int64)
        self._ordered_lengths = self._lengths[self.order]
        self.source_counts = self.info['source_counts']
        self._stream = None

    def __len__(self):
        return self.info['rows']

    @property
    def lengths(self):
        return self._ordered_lengths

    def shuffle(self, seed):
        # Start from physical order every time, making a resume reproducible.
        self.order = self._initial_order.copy() if self._initial_order is not None else np.arange(len(self), dtype=np.int64)
        random.Random(seed).shuffle(self.order)
        self._ordered_lengths = self._lengths[self.order]
        return self

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self))) ]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._stream is None:
            self._stream = (self.root / self.info['data']['path']).open('rb')
        physical_index = int(self.order[index])
        self._stream.seek(int(self.offsets[physical_index]))
        import orjson
        row = orjson.loads(self._stream.readline())
        if self.split == 'train' and self._family_verified:
            family = 'grc' if physical_index < self.manifest['grc_rows'] else 'general'
            metadata = row.setdefault('metadata', {})
            if metadata.get('training_family', family) != family:
                raise ValueError('Prepared training family disagrees with its verified physical boundary')
            metadata['training_family'] = family
        return row

    def identity(self):
        return {'manifest': file_identity(self.path), 'split': self.split,
                'files': {key: file_identity(Path(self.path).parent / self.info[key]['path'])
                          for key in split_files(self.info)}}

    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        if self._initial_order is not None:
            self._initial_order._mmap.close()
        for index in (self.offsets, self._lengths):
            index._mmap.close()
