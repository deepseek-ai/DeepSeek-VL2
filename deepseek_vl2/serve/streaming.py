"""Threaded model generation with exception propagation."""

from threading import Thread


def stream_generation(generate, generation_config, streamer):
    """Yield finalized text, then propagate any generation-thread failure."""
    errors = []

    def run_generation():
        try:
            generate(**generation_config)
        except BaseException as exc:
            errors.append(exc)
            # The Transformers iterator otherwise waits forever if generation
            # raises before calling streamer.end(). Do not decode or flush
            # unfinished tokens here, which may itself raise.
            streamer.on_finalized_text("", stream_end=True)

    thread = Thread(target=run_generation)
    thread.start()

    yield from streamer
    # Even after the stop signal, the producer can still be unwinding.
    thread.join()
    if errors:
        raise errors[0]
