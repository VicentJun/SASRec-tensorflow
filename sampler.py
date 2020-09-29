import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def random_neq(l, r, s):
    t = np.random.randint(l, r)
    while t in s:
        t = np.random.randint(l, r)
    return t


class SeqDataset(Dataset):
    def __init__(self, user_train, usernum, itemnum, maxlen):
        self.user_train = user_train
        self.usernum = usernum
        self.itemnum = itemnum
        self.maxlen = maxlen
        # approximate size
        self.users = list(user_train.keys())

    def __len__(self):
        return len(self.users) * 10

    def __getitem__(self, idx):
        # random sample similar to original
        user = np.random.randint(1, self.usernum + 1)
        while user not in self.user_train or len(self.user_train[user]) <= 1:
            user = np.random.randint(1, self.usernum + 1)

        seq = np.zeros([self.maxlen], dtype=np.int64)
        pos = np.zeros([self.maxlen], dtype=np.int64)
        neg = np.zeros([self.maxlen], dtype=np.int64)
        nxt = self.user_train[user][-1]
        idx2 = self.maxlen - 1

        ts = set(self.user_train[user])
        for i in reversed(self.user_train[user][:-1]):
            seq[idx2] = i
            pos[idx2] = nxt
            if nxt != 0:
                neg[idx2] = random_neq(1, self.itemnum + 1, ts)
            nxt = i
            idx2 -= 1
            if idx2 == -1:
                break

        return user, seq, pos, neg


def collate_fn(batch):
    users, seqs, poss, negs = zip(*batch)
    users = np.array(users, dtype=np.int64)
    seqs = np.stack(seqs)
    poss = np.stack(poss)
    negs = np.stack(negs)
    return users, seqs, poss, negs


def get_dataloader(user_train, usernum, itemnum, batch_size=64, maxlen=50, num_workers=4):
    dataset = SeqDataset(user_train, usernum, itemnum, maxlen)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)

