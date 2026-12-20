# Changelog

## Documentation update (2026-12-20)
- Updated the README to reflect Groq's reduced free-tier limits (no changes to the app; version remains 1.5.0)

## v1.5.0 (2026-10-07)
- Added VAD (Voice Activity Detection), which extracts only the speech parts of a recording
- Silent recordings and silent parts are no longer sent to speech recognition (a countermeasure against text that was never spoken)
- Uses Silero VAD. The model file is bundled, so the setup file is about 10 MB larger
- If VAD is unavailable, the app automatically falls back to the previous volume-based check

## v1.4.0 (2026-09-05)
- Switched the speech recognition model from whisper-large-v3-turbo to the more accurate whisper-large-v3
- Free-tier limits (request count and audio seconds) are identical to turbo, so normal usage incurs no extra cost

## v1.3.2 (2026-09-01)
- Switched the AI Correction model from llama-3.3-70b-versatile (deprecated on Groq) to openai/gpt-oss-120b
- Adjusted reasoning_effort="low" and max_completion_tokens=512 for the new reasoning-capable model, fixing empty responses and mid-sentence truncation
- Added logging for empty AI responses (internal diagnostics only)

## v1.3.1 (2026-07-22)
- Fixed an issue on low-resolution displays (e.g., 1366x768) where the "Save and Close" button on the Settings screen could not be reached
- The Settings screen now auto-adjusts its height to the actual Windows work area, and switches to a vertically scrollable layout when the content doesn't fit
- The Save button is now pinned to the bottom of the window so it stays reachable on any screen size

## v1.3.0 (2026-07-18)
- The Settings screen title now shows the version number (e.g., Nasu Voice Settings - Ver.1.3.0)
- The version number is now managed in a single place (`version.py`), referenced by both the Settings screen and the installer

## v1.2.0 (2026-07-17)
- Settings screen now supports Japanese and English (follows the language selected in the installer)
- Added a note on the installer's Welcome screen that the selected language also applies to the Settings screen
- Added a Show/Hide toggle next to the Groq API key field; the Change API Key dialog now pre-fills the existing key
- Fixed the shortcut key "Change" button not working (a build dependency had been missing since v1.1.1)

## v1.1.2 (2026-07-16)
- Fixed a crash when launching the Settings screen alone with no config file (nasu_config.json) present (added the same auto-create-if-missing logic used by the main app)

## v1.1.1 (2026-07-14)
- Preventive fix for a possible stuck Ctrl key during paste (guaranteed key release via try/finally)
- Fixed the Select Additional Tasks screen showing Japanese text even when English was selected

## v1.1.0 (2026-06-29)
- Installer now supports both Japanese and English (language selectable at startup)
- Added troubleshooting steps to README for download/install issues

## v1.0.0 (2026-06-19)
- Initial release of Windows voice input tool
- Voice transcription via Groq Whisper API
- Toggle / Push-to-Talk mode switching
- Customizable shortcut key
- Language selection (99 languages supported)
- Custom dictionary (up to 30 words)
- LLM-based correction (auto-fix misrecognition, toggle on/off)
- Installer (Japanese only)
