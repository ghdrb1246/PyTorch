"""
torchtext.legacy 대체 모듈 (딥러닝 파이토치 교과서 7장 전용)

- 원래 torchtext.legacy(Field, BucketIterator, datasets.IMDB)는 torchtext 0.12에서 삭제됐고,
  torchtext 자체도 PyTorch 2.3 이후 버전과 함께 설치할 수 없습니다.
- 이 파일을 chap07 폴더(노트북과 같은 폴더)에 torchtext.py 이름으로 두면
  책 코드의 `import torchtext`, `torchtext.legacy.data.Field`, `from torchtext.legacy import datasets`
  줄을 고치지 않고 그대로 실행할 수 있습니다.
- 책 7장에서 쓰는 기능만 구현했습니다. 진짜 torchtext를 설치하지 마세요(PyTorch가 다른 버전으로 바뀝니다).
"""
import io
import math
import os
import random
import sys
import tarfile
import types
import urllib.request
from collections import Counter, OrderedDict, defaultdict
from glob import glob

import torch

__version__ = "0.0-compat"


# ---------------------------------------------------------------- Vocab
class Vocab:
    def __init__(self, counter, max_size=None, min_freq=1, specials=("<unk>", "<pad>")):
        counter = counter.copy()
        min_freq = max(min_freq, 1)
        self.itos = list(specials)
        for tok in specials:
            del counter[tok]
        max_size = None if max_size is None else max_size + len(self.itos)
        # 원본과 같은 순서: 알파벳순 정렬 후 빈도 내림차순(안정 정렬)
        words_and_frequencies = sorted(counter.items(), key=lambda tup: tup[0])
        words_and_frequencies.sort(key=lambda tup: tup[1], reverse=True)
        for word, freq in words_and_frequencies:
            if freq < min_freq or len(self.itos) == max_size:
                break
            self.itos.append(word)
        self.freqs = counter
        unk_index = self.itos.index("<unk>") if "<unk>" in self.itos else None
        if unk_index is None:
            self.stoi = {}
        else:
            self.stoi = defaultdict(lambda: unk_index)
        self.stoi.update({tok: i for i, tok in enumerate(self.itos)})
        self.vectors = None

    def __len__(self):
        return len(self.itos)


# ---------------------------------------------------------------- Field / Example / Dataset
class Field:
    def __init__(self, sequential=True, use_vocab=True, init_token=None, eos_token=None,
                 fix_length=None, dtype=torch.long, preprocessing=None, postprocessing=None,
                 lower=False, tokenize=None, include_lengths=False, batch_first=False,
                 pad_token="<pad>", unk_token="<unk>", pad_first=False, truncate_first=False,
                 stop_words=None, is_target=False):
        self.sequential = sequential
        self.use_vocab = use_vocab
        self.init_token = init_token
        self.eos_token = eos_token
        self.fix_length = fix_length
        self.dtype = dtype
        self.preprocessing = preprocessing
        self.postprocessing = postprocessing
        self.lower = lower
        self.tokenize = tokenize if tokenize is not None else str.split
        self.include_lengths = include_lengths
        self.batch_first = batch_first
        self.pad_token = pad_token if sequential else None
        self.unk_token = unk_token
        self.pad_first = pad_first
        self.truncate_first = truncate_first
        self.stop_words = set(stop_words) if stop_words else None
        self.is_target = is_target

    def preprocess(self, x):
        if self.sequential and isinstance(x, str):
            x = self.tokenize(x.rstrip("\n"))
        if self.lower:
            x = [t.lower() for t in x] if isinstance(x, list) else x.lower()
        if self.sequential and self.stop_words is not None:
            x = [w for w in x if w not in self.stop_words]
        if self.preprocessing is not None:
            x = self.preprocessing(x)
        return x

    def build_vocab(self, *args, **kwargs):
        counter = Counter()
        sources = []
        for arg in args:
            if isinstance(arg, Dataset):
                sources += [getattr(arg, name) for name, field in arg.fields.items() if field is self]
            else:
                sources.append(arg)
        for data in sources:
            for x in data:
                if not self.sequential:
                    x = [x]
                counter.update(x)
        specials = list(OrderedDict.fromkeys(
            tok for tok in [self.unk_token, self.pad_token, self.init_token, self.eos_token]
            + kwargs.pop("specials", []) if tok is not None))
        kwargs.pop("vectors", None)          # 책 코드는 vectors=None만 사용
        kwargs.pop("unk_init", None)
        self.vocab = Vocab(counter, specials=specials, **kwargs)

    def pad(self, minibatch):
        minibatch = list(minibatch)
        if not self.sequential:
            return minibatch
        n_extra = (self.init_token, self.eos_token).count(None)
        if self.fix_length is None:
            max_len = max(len(x) for x in minibatch)
        else:
            max_len = self.fix_length + n_extra - 2
        padded, lengths = [], []
        for x in minibatch:
            x = list(x[-max_len:] if self.truncate_first else x[:max_len])
            body = ([] if self.init_token is None else [self.init_token]) + x + \
                   ([] if self.eos_token is None else [self.eos_token])
            pad = [self.pad_token] * max(0, max_len - len(x))
            padded.append(pad + body if self.pad_first else body + pad)
            lengths.append(len(padded[-1]) - len(pad))
        return (padded, lengths) if self.include_lengths else padded

    def numericalize(self, arr, device=None):
        lengths = None
        if self.include_lengths:
            arr, lengths = arr
            lengths = torch.tensor(lengths, dtype=self.dtype, device=device)
        if self.use_vocab:
            if self.sequential:
                arr = [[self.vocab.stoi[x] for x in ex] for ex in arr]
            else:
                arr = [self.vocab.stoi[x] for x in arr]
        var = torch.tensor(arr, dtype=self.dtype, device=device)
        if self.sequential and not self.batch_first:
            var.t_()
        var = var.contiguous()
        return (var, lengths) if self.include_lengths else var

    def process(self, batch, device=None):
        return self.numericalize(self.pad(batch), device=device)


class Example:
    @classmethod
    def fromlist(cls, data, fields):
        ex = cls()
        for (name, field), val in zip(fields, data):
            if field is not None:
                setattr(ex, name, field.preprocess(val))
        return ex


class Dataset:
    sort_key = None

    def __init__(self, examples, fields, filter_pred=None):
        if filter_pred is not None:
            examples = [e for e in examples if filter_pred(e)]
        self.examples = list(examples)
        self.fields = OrderedDict(fields)

    def __getitem__(self, i):
        return self.examples[i]

    def __len__(self):
        return len(self.examples)

    def __iter__(self):
        return iter(self.examples)

    def __getattr__(self, attr):
        if attr in self.__dict__.get("fields", {}):
            return (getattr(x, attr) for x in self.examples)
        raise AttributeError(attr)

    def split(self, split_ratio=0.7, stratified=False, strata_field="label", random_state=None):
        if isinstance(split_ratio, float):
            ratios = [split_ratio, 1.0 - split_ratio, 0.0]
        else:
            ratios = list(split_ratio) + [0.0] * (3 - len(split_ratio))
            s = sum(ratios)
            ratios = [r / s for r in ratios]
        rnd = random.Random()
        if random_state is not None:
            rnd.setstate(random_state)
        idx = list(range(len(self.examples)))
        rnd.shuffle(idx)
        n = len(idx)
        n_train = int(round(ratios[0] * n))
        n_test = int(round(ratios[1] * n))
        parts = [idx[:n_train], idx[n_train:n_train + n_test], idx[n_train + n_test:]]
        out = []
        for p in parts:
            d = Dataset([self.examples[i] for i in p], list(self.fields.items()))
            d.sort_key = self.sort_key
            out.append(d)
        train, test, val = out
        return (train, val, test) if ratios[2] > 0 else (train, test)


# ---------------------------------------------------------------- Iterator
class Batch:
    def __init__(self, data, dataset, device):
        self.batch_size = len(data)
        self.dataset = dataset
        self.fields = dataset.fields.keys()
        for name, field in dataset.fields.items():
            if field is not None:
                setattr(self, name, field.process([getattr(x, name) for x in data], device=device))

    def __len__(self):
        return self.batch_size


class BucketIterator:
    def __init__(self, dataset, batch_size, sort_key=None, device=None, train=True,
                 repeat=False, shuffle=None, sort=None, sort_within_batch=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.device = device
        self.train = train
        self.sort_key = sort_key or getattr(dataset, "sort_key", None) or (lambda ex: 0)
        self.sort = (not train) if sort is None else sort
        self.shuffle = train if shuffle is None else shuffle
        self.sort_within_batch = self.sort if sort_within_batch is None else sort_within_batch

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def _batches(self):
        data = list(self.dataset.examples)
        bs = self.batch_size
        if self.sort:
            data.sort(key=self.sort_key)
            return [data[i:i + bs] for i in range(0, len(data), bs)]
        if self.shuffle:
            random.shuffle(data)
        batches = []
        for i in range(0, len(data), bs * 100):          # 원본 pool(): 100배치 단위로 길이 정렬
            chunk = sorted(data[i:i + bs * 100], key=self.sort_key)
            batches += [chunk[j:j + bs] for j in range(0, len(chunk), bs)]
        if self.shuffle:
            random.shuffle(batches)
        return batches

    def __iter__(self):
        for b in self._batches():
            if self.sort_within_batch:
                b = sorted(b, key=self.sort_key, reverse=True)
            yield Batch(b, self.dataset, self.device)

    @classmethod
    def splits(cls, datasets, batch_sizes=None, **kwargs):
        if batch_sizes is None:
            batch_sizes = [kwargs.pop("batch_size")] * len(datasets)
        out = []
        for i, d in enumerate(datasets):
            out.append(cls(d, batch_size=batch_sizes[i], train=(i == 0), **kwargs))
        return tuple(out)


Iterator = BucketIterator


# ---------------------------------------------------------------- IMDB
class IMDB(Dataset):
    url = "http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
    dirname = "aclImdb"
    name = "imdb"

    @staticmethod
    def sort_key(ex):
        return len(ex.text)

    def __init__(self, path, text_field, label_field, **kwargs):
        fields = [("text", text_field), ("label", label_field)]
        examples = []
        for label in ["pos", "neg"]:
            for fname in sorted(glob(os.path.join(path, label, "*.txt"))):
                with io.open(fname, "r", encoding="utf-8") as f:
                    text = f.readline()
                examples.append(Example.fromlist([text, label], fields))
        super().__init__(examples, fields, **kwargs)

    @classmethod
    def download(cls, root):
        path = os.path.join(root, cls.name)
        folder = os.path.join(path, cls.dirname)
        if os.path.isdir(os.path.join(folder, "train", "pos")):
            return folder
        os.makedirs(path, exist_ok=True)
        tgz = os.path.join(path, "aclImdb_v1.tar.gz")
        if not os.path.exists(tgz):
            print("IMDB 내려받는 중(약 84MB):", cls.url)
            urllib.request.urlretrieve(cls.url, tgz)
        print("압축 푸는 중... (Windows에서는 몇 분 걸릴 수 있습니다)")
        with tarfile.open(tgz, "r:gz") as tar:
            members = [m for m in tar.getmembers()
                       if "/unsup/" not in m.name and not m.name.endswith(".feat")]
            tar.extractall(path, members=members)
        return folder

    @classmethod
    def splits(cls, text_field, label_field, root=".data", train="train", test="test", **kwargs):
        folder = cls.download(root)
        train_data = cls(os.path.join(folder, train), text_field, label_field, **kwargs)
        test_data = cls(os.path.join(folder, test), text_field, label_field, **kwargs)
        return train_data, test_data


# ---------------------------------------------------------------- 모듈 구조: torchtext.legacy.data / datasets
data = types.ModuleType(__name__ + ".legacy.data")
for _n in ["Field", "Example", "Dataset", "Batch", "BucketIterator", "Iterator", "Vocab"]:
    setattr(data, _n, globals()[_n])
datasets = types.ModuleType(__name__ + ".legacy.datasets")
datasets.IMDB = IMDB
legacy = types.ModuleType(__name__ + ".legacy")
legacy.data, legacy.datasets = data, datasets
sys.modules[__name__ + ".legacy"] = legacy
sys.modules[__name__ + ".legacy.data"] = data
sys.modules[__name__ + ".legacy.datasets"] = datasets
__path__ = []  # `from torchtext.legacy import datasets`가 동작하도록 패키지처럼 표시
