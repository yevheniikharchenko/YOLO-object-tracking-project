import threading
import imageio
import queue

class AsyncVideoWriter:
    def __init__(self, output_path, fps, codec='libx264', pixelformat='yuv420p', macro_block_size=1):
        self.frame_queue = queue.Queue(maxsize=128)
        self.output_path = output_path
        self.fps = fps
        self.codec = codec
        self.pixelformat = pixelformat
        self.macro_block_size = macro_block_size

        self.stopped = False

        self.worker_thread = threading.Thread(target=self._write_worker, daemon=True)
        self.worker_thread.start()

    def _write_worker(self):
        writer = imageio.get_writer(
            self.output_path,
            fps=self.fps,
            codec=self.codec,
            pixelformat=self.pixelformat,
            macro_block_size=self.macro_block_size
        )

        while True:
            try:
                frame = self.frame_queue.get(timeout=1.0)

                if frame is None:
                    self.frame_queue.task_done()
                    break

                writer.append_data(frame)
                self.frame_queue.task_done()

            except queue.Empty:
                if self.stopped:
                    break

        writer.close()

    def write(self, frame):
        if not self.stopped:
            self.frame_queue.put(frame, block=True)

    def close(self):
        self.stopped = True
        self.frame_queue.put(None)
        self.worker_thread.join()

if __name__ == "__main__":
    pass