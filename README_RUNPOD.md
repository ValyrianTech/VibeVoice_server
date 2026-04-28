# VibeVoice Server - RunPod Template

High-quality text-to-speech with voice cloning using Microsoft's VibeVoice model.

**Requires CUDA 12.8**

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/base_tts/?text=Hello` | TTS with default voice |
| `GET` | `/synthesize_speech/?text=Hello&voice=my_voice` | TTS with custom voice |
| `POST` | `/upload_audio/` | Upload reference audio for voice cloning |
| `POST` | `/change_voice/` | Voice conversion on existing audio |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `VIBEVOICE_MODEL_PATH` | `/workspace/models/vibevoice/VibeVoice-Large` | Path to model |
| `VIBEVOICE_TOKENIZER_PATH` | `/workspace/models/vibevoice/tokenizer` | Path to tokenizer |

## Links

- **GitHub**: https://github.com/ValyrianTech/VibeVoice_server
- **Linktree**: https://linktr.ee/valyriantech
- **Patreon**: https://patreon.com/valyriantech

## License

MIT License
