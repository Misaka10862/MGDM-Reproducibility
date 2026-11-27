from concurrent.futures import ProcessPoolExecutor
import fcntl
import os
import pickle

import lmdb
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from ..data import ProteinLigandData, torchify_dict
from ..protein_ligand import PDBProtein, parse_sdf_file


class IndexUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'Unexpected object in dataset index: {module}.{name}')


def parse_entry(task):
    index, raw_path, record = task
    pocket_fn, ligand_fn = record[:2]
    if pocket_fn is None:
        return None, 'missing pocket'
    try:
        ligand = parse_sdf_file(os.path.join(raw_path, ligand_fn))
        pocket = PDBProtein(os.path.join(raw_path, pocket_fn)).to_dict_atom_cutoff(ligand['pos'], 8.0)
        if len(pocket['element']) == 0:
            return None, f'{pocket_fn}: empty pocket'
        data = ProteinLigandData.from_protein_ligand_dicts(
            protein_dict=torchify_dict(pocket), ligand_dict=torchify_dict(ligand),
        )
        data.protein_filename = pocket_fn
        data.ligand_filename = ligand_fn
        return (str(index).encode(), (pocket_fn, ligand_fn), pickle.dumps(data)), None
    except (AssertionError, AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return None, f'{ligand_fn}: {error}'



class PocketLigandPairDataset(Dataset):

    def __init__(self, raw_path, dataset='crossdock', transform=None, prepare_workers=1):
        super().__init__()
        self.raw_path = os.fspath(raw_path).rstrip('/')
        if dataset == 'pdbind':
            self.file_path = './data/pdbind/'
            self.file_path = self.raw_path
            self.index_path = os.path.join(self.file_path, 'index.pkl')
            self.processed_path = os.path.join(self.file_path, 'pdbind_processed.lmdb')
            # print(self.processed_path)
            self.name2id_path = os.path.join(self.file_path, 'pdbind_name2id.pt')
        else:
            self.file_path = self.raw_path
            self.index_path = os.path.join(self.raw_path, 'index.pkl')  # crossdock 'crossdock_cutoff/'+
            name = os.path.basename(self.raw_path)
            self.processed_path = os.path.join(self.raw_path, name + '_processed.lmdb')
            self.name2id_path = os.path.join(self.raw_path, name + '_name2id.pt')

        # self.name2id_path = os.path.join(os.path.dirname(self.raw_path), os.path.basename(self.raw_path) + '_name2id.pt')
        self.transform = transform
        self.db = None

        self.keys = None

        # print(self.processed_path)

        # print(os.path.exists(self.processed_path))
        if not (os.path.exists(self.processed_path) and os.path.exists(self.name2id_path)):
            with open(self.processed_path + '.prepare.lock', 'a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not os.path.exists(self.processed_path):
                    self._process(prepare_workers)
                if not os.path.exists(self.name2id_path):
                    self._precompute_name2id()
        self.name2id = torch.load(self.name2id_path, map_location='cpu', weights_only=True)

    def __getstate__(self):
        return {**self.__dict__, 'db': None, 'keys': None}

    def _connect_db(self):
        """
            Establish read-only database connection
        """
        assert self.db is None, 'A connection has already been opened.'
        self.db = lmdb.open(
            self.processed_path,
            map_size=10 * (1024 * 1024 * 1024),  # 10GB
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.db.begin() as txn:
            self.keys = list(txn.cursor().iternext(values=False))

    def _close_db(self):
        self.db.close()
        self.db = None
        self.keys = None

    def _process(self, workers):
        with open(self.index_path, 'rb') as stream:
            index = IndexUnpickler(stream).load()
        tasks = ((i, self.raw_path, item) for i, item in enumerate(index))
        staging = f'{self.processed_path}.building-{os.getpid()}'
        db = lmdb.open(
            staging,
            map_size=10 * (1024 * 1024 * 1024),  # 10GB
            create=True,
            subdir=False,
            lock=False,
        )
        names = []
        skipped = 0
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool, db.begin(write=True) as txn:
                for result, error in tqdm(pool.map(parse_entry, tasks, chunksize=32), total=len(index), desc='Parsing'):
                    if result is None:
                        skipped += 1
                        if skipped <= 10:
                            print(f'Skipped: {error}')
                        continue
                    key, name, payload = result
                    txn.put(key, payload)
                    names.append((key, name))
        finally:
            db.close()
        if not names:
            raise ValueError(f'No usable examples in {self.index_path}')
        print(f'Prepared {len(names)} complexes, skipped {skipped}.')
        os.replace(staging, self.processed_path)
        self._save_name2id({name: i for i, (_, name) in enumerate(sorted(names))})

    def _save_name2id(self, name2id):
        staging = f'{self.name2id_path}.building-{os.getpid()}'
        torch.save(name2id, staging)
        os.replace(staging, self.name2id_path)

    def _precompute_name2id(self):
        name2id = {}
        for i in tqdm(range(self.__len__()), 'Indexing'):
            # if i<63340:
            #     continue
            try:
                data = pickle.loads(self.db.begin().get(self.keys[i]))
            except AssertionError as e:
                print(i, e)
                continue
            name = (data.protein_filename, data.ligand_filename)
            name2id[name] = i
        self._save_name2id(name2id)
        self._close_db()

    def __len__(self):
        if self.db is None:
            self._connect_db()
        return len(self.keys)

    def __getitem__(self, idx):
        if self.db is None:
            self._connect_db()
        # print(idx)
        key = self.keys[idx]
        data = pickle.loads(self.db.begin().get(key))
        data.id = idx
        # if not data.protein_pos.size(0)>0:
        #     print(idx)
        #     print(key)
        assert data.protein_pos.size(0) > 0
        if self.transform is not None:
            data = self.transform(data)
        return data


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=str)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    dataset = PocketLigandPairDataset(args.path, prepare_workers=args.workers)
    print(f'{len(dataset):,} complexes')
