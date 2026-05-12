import librosa
import numpy as np
import soundfile as sf

from pathlib import Path


def add_noise(audio, noise_factor=0.005):

    noise = np.random.randn(len(audio))

    augmented_audio = audio + noise_factor * noise

    return augmented_audio


def time_shift(audio, shift_max=0.2):

    shift = int(
        np.random.randint(
            len(audio) * shift_max
        )
    )

    return np.roll(audio, shift)


def pitch_shift(audio, sr, n_steps=2):

    return librosa.effects.pitch_shift(
        audio,
        sr=sr,
        n_steps=n_steps
    )


def time_stretch(audio, rate=1.2):

    return librosa.effects.time_stretch(
        audio,
        rate=rate
    )


def save_audio(audio, sr, save_path):

    sf.write(
        save_path,
        audio,
        sr
    )


if __name__ == "__main__":

    input_audio = Path(
        "data/raw/Respiratory_Sound_Database/Respiratory_Sound_Database/audio_and_txt_files/101_1b1_Al_sc_Meditron.wav"
    )

    output_folder = Path(
        "data/augmented_audio"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    audio, sr = librosa.load(
        input_audio,
        sr=None
    )


    noisy_audio = add_noise(audio)

    save_audio(
        noisy_audio,
        sr,
        output_folder / "noisy.wav"
    )


    shifted_audio = time_shift(audio)

    save_audio(
        shifted_audio,
        sr,
        output_folder / "shifted.wav"
    )


    pitched_audio = pitch_shift(
        audio,
        sr
    )

    save_audio(
        pitched_audio,
        sr,
        output_folder / "pitched.wav"
    )


    stretched_audio = time_stretch(audio)

    save_audio(
        stretched_audio,
        sr,
        output_folder / "stretched.wav"
    )


    print("Audio Augmentation Complete")