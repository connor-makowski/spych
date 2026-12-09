from typing import TYPE_CHECKING, Any, Callable, Optional
import io
import os
import threading
import time
import wave

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

if TYPE_CHECKING:
    import numpy as np

_MIXER_INIT_LOCK = threading.Lock()


class Speaker:
    def __init__(
        self,
        voice: str = "",
        backend: str = "",
        language_id: str = "",
        async_init: bool = False,
    ) -> None:
        """
        Usage:

        - Initializes a Speaker that converts text to speech.
          Attempts to use Chatterbox (high quality, slower) first.
          Falls back to Kokoro (lightweight) if Chatterbox is not available.

        Optional:

        - `voice`:
            - Type: str
            - What: Voice name used by the active backend.
              For Chatterbox: a wave voice name (e.g. "af_heart") or a path to a
              .wav file. Wave voices are downloaded from the spych repo on first use.
              For Kokoro: a Kokoro voice name (e.g. "af_heart", "bm_george").
              The same short names (af_heart, bm_george, etc.) work for both backends.
            - Default: "" — Chatterbox requires a voice and will raise ValueError if
              empty; Kokoro defaults to "af_heart".

        - `backend`:
            - Type: str
            - What: Explicit backend to use ("chatterbox", "kokoro", or
              "chatterbox_multilingual").
            - Default: "" (priority order: Chatterbox → Kokoro)

        - `language_id`:
            - Type: str
            - What: BCP-47 language code forwarded to ChatterboxMultilingualBackend
              when backend="chatterbox_multilingual" (e.g. "es", "en", "fr").
            - Default: "" (resolved to "en" by the multilingual backend)

        - `async_init`:
            - Type: bool
            - What: When True, initializes pygame and loads the TTS backend in a
              background daemon thread so startup does not block. The first
              `speak()` / `backend` access automatically waits for warm-up to finish.
            - Default: False
        """
        self.voice = voice
        self.interrupted = threading.Event()
        self.speaking_complete = threading.Event()
        self.speaking_complete.set()
        self.__playback_started__ = False
        self.on_playback_start = None
        self.on_playback_complete = None

        self._backend: Any = None
        self._backend_error: Optional[Exception] = None
        self._ready = threading.Event()
        self._mixer_initialized = False
        self._async_init = async_init

        if async_init:
            self._init_thread: Optional[threading.Thread] = threading.Thread(
                target=self._init_backend,
                args=(backend, language_id),
                daemon=True,
            )
            self._init_thread.start()
        else:
            self._init_thread = None
            self._init_backend(backend, language_id)
            if self._backend_error is not None:
                raise self._backend_error

    def _init_backend(self, backend_name: str, language_id: str) -> None:
        """Initializes pygame mixer and loads the requested TTS backend."""
        try:
            import pygame
            from spych.speaker.backends import get_backend

            with _MIXER_INIT_LOCK:
                if not pygame.mixer.get_init():
                    pygame.mixer.init()
            self._mixer_initialized = True

            self._backend = get_backend(
                speaker=self,
                voice=self.voice,
                backend_name=backend_name,
                language_id=language_id,
                quiet=self._async_init,
            )
        except Exception as exc:
            self._backend_error = exc
        finally:
            self._ready.set()

    @property
    def is_ready(self) -> bool:
        """Returns True once background TTS initialization has completed."""
        return self._ready.is_set()

    def wait_until_ready(self) -> None:
        """Blocks until TTS initialization completes; re-raises any init error."""
        self._ready.wait()
        if self._backend_error is not None:
            raise self._backend_error

    @property
    def backend(self) -> Any:
        """Returns the initialized TTS backend, waiting for async warm-up if needed."""
        self.wait_until_ready()
        return self._backend

    @backend.setter
    def backend(self, value: Any) -> None:
        self._backend = value
        self._backend_error = None
        self._ready.set()

    def play_pcm_array(self, audio: "np.ndarray", sample_rate: int) -> None:
        """Helper to play a numpy PCM array via pygame."""
        import numpy as np
        import pygame

        if not self.__playback_started__:
            self.__playback_started__ = True
            if self.on_playback_start:
                self.on_playback_start()

        pcm = (audio.flatten() * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())

        buf.seek(0)
        pygame.mixer.music.load(buf)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            if self.interrupted.is_set():
                pygame.mixer.music.stop()
                return
            time.sleep(0.05)

    def speak(self, text: str) -> None:
        """
        Usage:

        - Converts text to speech and plays it through the system audio output.
          Blocks until playback is complete.
        """
        self.interrupted.clear()
        backend = self.backend
        if self.interrupted.is_set():
            return
        backend.speak(text)

    def speak_async(
        self, text: str, on_complete: Optional[Callable[[], None]] = None
    ) -> None:
        """
        Usage:

        - Converts text to speech and plays it through the system audio output in
          a background thread. Does not block the main thread.

        Optional:

        - `on_complete`:
            - Type: Callable[[], None] | None
            - What: Callback triggered after playback finishes (even if interrupted).
            - Default: None
        """

        def run_speak():
            try:
                if not self.interrupted.is_set():
                    backend = self.backend
                    if not self.interrupted.is_set():
                        backend.speak(text)
            except Exception:
                pass
            finally:
                self.speaking_complete.set()
                if on_complete:
                    on_complete()
                if self.on_playback_complete:
                    self.on_playback_complete()

        self.speaking_complete.clear()
        self.interrupted.clear()
        self.__playback_started__ = False
        threading.Thread(target=run_speak, daemon=True).start()

    def wait_for_speak(self) -> None:
        """Blocks until the current speak call is complete."""
        self.speaking_complete.wait()

    def is_speaking(self) -> bool:
        """Returns True if a speak call is in progress."""
        return not self.speaking_complete.is_set()

    def interrupt(self) -> None:
        """Stops any in-progress speak call immediately."""
        self.interrupted.set()
        if self._mixer_initialized:
            import pygame

            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
