from collections import OrderedDict


class _LRU:
    """Tiny OrderedDict LRU; maxsize<=0 means unbounded."""

    __slots__ = ("maxsize", "_d")

    def __init__(self, maxsize: int):
        self.maxsize = int(maxsize)
        self._d: OrderedDict = OrderedDict()

    def __len__(self):
        return len(self._d)

    def __contains__(self, key):
        return key in self._d

    def get(self, key, default=None):
        if key not in self._d:
            return default
        self._d.move_to_end(key)
        return self._d[key]

    def __getitem__(self, key):
        self._d.move_to_end(key)
        return self._d[key]

    def __setitem__(self, key, value):
        if key in self._d:
            self._d.move_to_end(key)
        self._d[key] = value
        if self.maxsize > 0:
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)

    def clear(self):
        self._d.clear()
