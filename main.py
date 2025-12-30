from RealtimeSTT import AudioToTextRecorder
import pyperclip
import pyautogui
import ssl


def process_text(text):
    """
    Обрабатывает транскрибированный текст.

    Использует буфер обмена для вставки текста,
    так как pyautogui.typewrite() не поддерживает Unicode.
    """
    # Очищаем строку с realtime preview перед выводом финального текста
    # \r - возврат в начало строки, \033[K - очистка до конца строки
    print(f"\r\033[K[Распознано]: {text}")
    # Копируем в буфер обмена и вставляем (поддержка Unicode!)
    pyperclip.copy(text + " ")
    pyautogui.hotkey('command', 'v')  # Cmd+V для macOS


def process_realtime(text):
    """Callback для realtime обновлений (опционально)."""
    # \r - возврат в начало строки, \033[K - очистка до конца строки
    print(f"\r\033[K[Realtime]: {text}", end='', flush=True)


if __name__ == '__main__':
    print("=" * 50)
    print("Программа транскрибации речи в текст")
    print("=" * 50)
    print("\nКак это работает:")
    print("1. Запустите программу и дождитесь сообщения 'speak now'")
    print("2. Переключитесь в любое приложение "
          "(текстовый редактор, браузер, и т.д.)")
    print("3. Поставьте курсор туда, куда хотите ввести текст")
    print("4. Говорите - текст будет автоматически вводиться в активное окно")
    print("5. Нажмите Ctrl+C для остановки\n")
    print("Ожидание инициализации...")

    # Disable SSL verification as a workaround for certificate issues on macOS
    # This allows torch.hub to download models despite SSL certificate problems
    # For a permanent fix, install SSL certificates:
    # /Applications/Python\ 3.12/Install\ Certificates.command
    original_ssl_context = ssl._create_default_https_context
    ssl._create_default_https_context = ssl._create_unverified_context

    try:
        # ============================================================
        # ОПТИМИЗАЦИЯ СКОРОСТИ RealtimeSTT
        # ============================================================
        # Модели (от быстрых к медленным):
        #   tiny -> base -> small -> medium -> large-v2 -> large-v3
        #
        # Стратегия: маленькая модель для realtime + большая для финала
        # ============================================================

        recorder = AudioToTextRecorder(
            # === ОСНОВНАЯ МОДЕЛЬ (финальная транскрипция) ===
            # "small" - хороший баланс скорость/качество
            # "medium" - лучше качество, медленнее
            # "large-v3" - максимальное качество, самая медленная
            model="small",
            # === ЯЗЫК ===
            # None = автодетекция (медленнее)
            # "ru" или "en" = фиксированный язык (быстрее)
            language="en",

            # === КВАНТИЗАЦИЯ ===
            # "int8" - максимальная скорость
            # "float16" - баланс (требует GPU)
            compute_type="int8",

            # === BEAM SEARCH ===
            beam_size=1,  # 1 = greedy (быстро), 5 = точнее

            # === REALTIME ТРАНСКРИПЦИЯ ===
            # Показывает текст ДО окончания фразы
            enable_realtime_transcription=True,
            realtime_model_type="tiny",  # Быстрая модель для realtime
            realtime_processing_pause=0.1,  # Частота обновлений (сек)
            on_realtime_transcription_update=process_realtime,

            # === VAD (Voice Activity Detection) ===
            silero_use_onnx=True,  # ONNX быстрее PyTorch!
            silero_sensitivity=0.4,  # 0-1, меньше = менее чувствительный
            post_speech_silence_duration=0.3,  # Пауза до финализации (сек)
            min_length_of_recording=0.5,  # Мин. длина записи (сек)
            min_gap_between_recordings=0.3,  # Пауза между записями

            # === ДОПОЛНИТЕЛЬНО ===
            spinner=False,  # Отключаем спиннер для производительности
            no_log_file=True,  # Отключаем запись логов
        )
        print("\n✓ Транскрибатор готов к работе!")
        print("Realtime режим включен (tiny модель для preview)")
        print("Переключитесь в нужное приложение и начинайте говорить...\n")
    finally:
        ssl._create_default_https_context = original_ssl_context

    # Бесконечный цикл: слушаем микрофон и транскрибируем речь
    # Для каждого распознанного фрагмента вызывается функция process_text
    while True:
        recorder.text(process_text)
