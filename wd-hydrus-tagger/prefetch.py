"""Get the next files ready in the background while the current one is tagged.

Background threads run a function on the next few items (fetching a file from
Hydrus and decoding it, for example). The results are handed back strictly in
the original order, one at a time, so everything that happens with them
(logging, writing tags) stays exactly as ordered as before.
"""
import threading

# How many files are being prepared at once, and how many may be waiting ready.
WORKERS = 2
AHEAD = 3


class OrderedPrefetcher:
    """Iterate over (item, work(item)) in the original order, computed ahead on background threads.

    If work(item) raises, the error is raised by the iteration when that item's
    turn comes, so earlier items are still handed back first. At most `ahead`
    items beyond the one being used are prepared. close() (or leaving a with
    block) stops the threads; they are daemon threads, so a slow call can't keep
    the program from exiting.
    """

    def __init__(self, items, work, workers=WORKERS, ahead=AHEAD):
        self._items = list(items)
        self._work = work
        self._ahead = max(1, int(ahead))
        self._cond = threading.Condition()
        self._results = {}
        self._next = 0          # next item a thread will take
        self._handed_out = 0    # items already returned by the iteration
        self._stop = False
        self._threads = [
            threading.Thread(target=self._run, name=f"prefetch-{n}", daemon=True)
            for n in range(max(1, int(workers)))
        ]
        for thread in self._threads:
            thread.start()

    def _run(self):
        while True:
            with self._cond:
                while (not self._stop and self._next < len(self._items)
                       and self._next >= self._handed_out + self._ahead):
                    self._cond.wait()
                if self._stop or self._next >= len(self._items):
                    return
                index = self._next
                self._next += 1
            try:
                result = (self._work(self._items[index]), None)
            except BaseException as e:  # noqa: BLE001 - handed to the caller in order
                result = (None, e)
            with self._cond:
                if self._stop:
                    return
                self._results[index] = result
                self._cond.notify_all()

    def __iter__(self):
        for index, item in enumerate(self._items):
            with self._cond:
                while index not in self._results:
                    if self._stop:
                        return
                    # A timeout keeps Ctrl+C working while waiting on Windows.
                    self._cond.wait(0.1)
                value, error = self._results.pop(index)
                self._handed_out = index + 1
                self._cond.notify_all()
            if error is not None:
                raise error
            yield item, value

    def close(self):
        with self._cond:
            self._stop = True
            self._results.clear()
            self._cond.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False