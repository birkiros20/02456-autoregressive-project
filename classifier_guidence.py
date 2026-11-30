import csv
from pathlib import Path

import torch

from protgen.data.make_data import AA, FAMILIES
from protgen.models.classifier import Classifier
from protgen.models.transformer import Transformer


# Experiment settings
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_FAMILY = "AcyP"  # "AcyP", "HPr", or "HU"
GUIDANCE_STRENGTHS = (0.0, 0.5, 1.0, 2.0)
NUM_SAMPLES = 8        # Small initial run; increase for the actual experiment
SEQUENCE_LENGTH = 95
SEED = 42

# Matches the dataset vocabulary: PAD=0, BOS=1, EOS=2, amino acids=3..22
BOS_ID = 1
VOCAB_SIZE = len(AA) + 3


def make_transformer():
    return Transformer(
        d_model=128,
        num_heads=4,
        d_ff=256,
        dropout=0.1,
        num_layers=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    ).to(DEVICE)


def load_models():
    generator = make_transformer()
    generator.load_state_dict(
        torch.load(
            "runs/transformer_best.pt",
            map_location=DEVICE,
            weights_only=True,
        )
    )
    generator.eval()

    # Separate backbone: loading the classifier checkpoint must not
    # overwrite the generator's weights.
    classifier = Classifier(
        pretrained_model=make_transformer(),
        hidden_dim=128,
        output_dim=len(FAMILIES),
        vocab_size=VOCAB_SIZE,
    ).to(DEVICE)

    # The classifier checkpoint includes its pretrained backbone.
    classifier.load_state_dict(
        torch.load(
            "runs/classifier_best.pt",
            map_location=DEVICE,
            weights_only=True,
        )
    )
    classifier.eval()

    return generator, classifier


@torch.inference_mode()
def generate_sequence(generator, classifier, family_id, strength, rng):
    prefix = torch.tensor([[BOS_ID]], device=DEVICE)
    amino_acid_ids = torch.arange(3, VOCAB_SIZE, device=DEVICE)

    for _ in range(SEQUENCE_LENGTH):
        # Generator distribution for the next token.
        next_logits = generator(prefix)[0, -1]
        generator_log_probs = next_logits.log_softmax(dim=-1)
        scores = generator_log_probs[amino_acid_ids]

        if strength != 0:
            # One candidate sequence for each possible next amino acid.
            candidates = torch.cat(
                [
                    prefix.expand(len(AA), -1),
                    amino_acid_ids[:, None],
                ],
                dim=1,
            )

            # Last-position prediction includes the candidate amino acid.
            family_logits = classifier(candidates)[:, -1, :]
            family_log_probs = family_logits.log_softmax(dim=-1)

            scores = (
                scores
                + strength * family_log_probs[:, family_id]
            )

        # Normalize over the 20 amino acids and sample.
        probabilities = scores.softmax(dim=-1)
        selected = torch.multinomial(
            probabilities,
            num_samples=1,
            generator=rng,
        )
        next_token = amino_acid_ids[selected].reshape(1, 1)
        prefix = torch.cat([prefix, next_token], dim=1)

    sequence = "".join(
        AA[token_id - 3]
        for token_id in prefix[0, 1:].tolist()
    )

    # Evaluate the completed sequence using the same predictor.
    family_probs = classifier(prefix)[0, -1].softmax(dim=-1)
    predicted_family = FAMILIES[family_probs.argmax().item()]
    target_probability = family_probs[family_id].item()

    return sequence, predicted_family, target_probability


def main():
    if not 1 <= SEQUENCE_LENGTH <= 127:
        raise ValueError("SEQUENCE_LENGTH must be between 1 and 127.")

    family_id = FAMILIES.index(TARGET_FAMILY)
    generator, classifier = load_models()

    output_dir = Path("results/sequences")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")

    for strength in GUIDANCE_STRENGTHS:
        # Reset the sampling seed for each guidance setting.
        rng = torch.Generator(device=DEVICE).manual_seed(SEED)

        setting = f"cg_{TARGET_FAMILY}_lambda_{strength:g}"
        output_path = output_dir / f"{setting}.csv"
        rows = []

        for sample_index in range(NUM_SAMPLES):
            sequence, predicted_family, target_probability = (
                generate_sequence(
                    generator,
                    classifier,
                    family_id,
                    strength,
                    rng,
                )
            )

            rows.append({
                "setting": setting,
                "target_family": TARGET_FAMILY,
                "guidance_strength": strength,
                "predicted_family": predicted_family,
                "target_probability": target_probability,
                "sequence": sequence,
            })

            print(
                f"{setting} | sample {sample_index + 1}/{NUM_SAMPLES}"
                f" | predicted={predicted_family}"
                f" | P(target)={target_probability:.3f}"
            )

        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        target_fraction = sum(
            row["predicted_family"] == TARGET_FAMILY
            for row in rows
        ) / len(rows)

        print(
            f"Saved {output_path}"
            f" | predicted target-family membership: {target_fraction:.1%}\n"
        )


if __name__ == "__main__":
    main()