"""Train the Random Forest theft-detection model."""
from django.core.management.base import BaseCommand, CommandError

from core.ml.train_model import DatasetValidationError, train_model


class Command(BaseCommand):
    help = "Train the Random Forest classifier and save the model and metadata."

    def handle(self, *args, **options):
        self.stdout.write("Loading dataset and training Random Forest model...")
        try:
            metadata = train_model()
        except DatasetValidationError as exc:
            raise CommandError(str(exc))
        except Exception as exc:  # pragma: no cover - surfaced to operator
            raise CommandError(f"Training failed: {exc}")

        metrics = metadata["metrics"]
        self.stdout.write(self.style.SUCCESS("Model trained and saved."))
        self.stdout.write(f"  Model file      : {metadata['model_file']}")
        self.stdout.write(f"  Dataset records : {metadata['dataset_size']}")
        self.stdout.write(f"  Train / test    : {metadata['train_size']} / {metadata['test_size']}")
        self.stdout.write(f"  Split strategy  : {metadata['split_strategy']}")
        self.stdout.write(f"  Accuracy        : {metrics['accuracy']:.4f}")
        self.stdout.write(f"  Precision       : {metrics['precision']:.4f}")
        self.stdout.write(f"  Recall          : {metrics['recall']:.4f}")
        self.stdout.write(f"  F1 score        : {metrics['f1_score']:.4f}")
        self.stdout.write("\nClassification report:")
        self.stdout.write(metadata["classification_report_text"])
        self.stdout.write(self.style.WARNING(
            "These metrics come from synthetic data and do not imply production readiness."
        ))
