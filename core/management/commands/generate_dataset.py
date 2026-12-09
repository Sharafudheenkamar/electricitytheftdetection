"""Generate the synthetic electricity consumption dataset."""
from django.core.management.base import BaseCommand

from core.ml.dataset_generator import dataset_summary, generate_dataset
from core.ml.feature_config import DATASET_PATH, DATASET_RECORDS, DATASET_SEED


class Command(BaseCommand):
    help = "Generate the synthetic training dataset (>= 10,000 records by default)."

    def add_arguments(self, parser):
        parser.add_argument("--records", type=int, default=DATASET_RECORDS,
                            help="Approximate number of records to generate.")
        parser.add_argument("--seed", type=int, default=DATASET_SEED,
                            help="Random seed for reproducibility.")
        parser.add_argument("--output", type=str, default=str(DATASET_PATH),
                            help="Destination CSV path.")

    def handle(self, *args, **options):
        self.stdout.write("Generating synthetic electricity consumption dataset...")
        try:
            df = generate_dataset(
                output_path=options["output"],
                total_records=options["records"],
                seed=options["seed"],
            )
        except Exception as exc:
            self.stderr.write(self.style.ERROR(f"Dataset generation failed: {exc}"))
            raise

        summary = dataset_summary(df)
        self.stdout.write(self.style.SUCCESS("Dataset generated successfully."))
        self.stdout.write(f"  Location        : {summary['location']}")
        self.stdout.write(f"  Total records   : {summary['total_records']}")
        self.stdout.write(f"  Normal (0)      : {summary['normal_records']} ({summary['normal_percent']}%)")
        self.stdout.write(f"  Suspicious (1)  : {summary['suspicious_records']} ({summary['suspicious_percent']}%)")
        self.stdout.write(f"  Consumer groups : {summary['groups']}")
        self.stdout.write(self.style.WARNING(
            "Note: this dataset is synthetic and is not real utility-company data."
        ))
