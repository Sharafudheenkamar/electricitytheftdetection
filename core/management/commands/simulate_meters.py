"""Run the smart-meter simulation loop from the command line."""
import time

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from core.models import SimulationScenario, SmartMeter
from core.services import theft_detector
from core.services.meter_simulator import simulate_cycle


class Command(BaseCommand):
    help = "Simulate smart-meter readings for a finite number of cycles."

    def add_arguments(self, parser):
        parser.add_argument("--cycles", type=int, default=10,
                            help="Number of cycles to run (default: 10).")
        parser.add_argument("--interval", type=float, default=60.0,
                            help="Seconds to wait between cycles (default: 60).")
        parser.add_argument("--interval-hours", type=float, default=1.0,
                            help="Simulated hours represented by each reading interval.")
        parser.add_argument("--scenario", choices=[c[0] for c in SimulationScenario.choices],
                            help="Override the scenario for all processed meters.")
        parser.add_argument("--meter", type=str, help="Only simulate this meter number.")
        parser.add_argument("--extra-loss", type=float, default=None,
                            help="Optional extra transformer loss percentage.")
        parser.add_argument("--no-detection", action="store_true",
                            help="Skip predictions and alerts after simulation.")
        parser.add_argument("--seed", type=int, default=None)

    def handle(self, *args, **options):
        cycles = options["cycles"]
        if cycles < 1:
            raise CommandError("--cycles must be at least 1.")

        meters = None
        if options["meter"]:
            meter = SmartMeter.objects.filter(meter_number=options["meter"]).first()
            if not meter:
                raise CommandError(f"Meter '{options['meter']}' was not found.")
            meters = [meter]

        scenario_map = {}
        if options["scenario"]:
            target_meters = meters or SmartMeter.objects.all()
            scenario_map = {m.pk: options["scenario"] for m in target_meters}

        self.stdout.write(self.style.SUCCESS(
            f"Starting simulation: {cycles} cycle(s), {options['interval']}s apart, "
            f"{options['interval_hours']} simulated hour(s) per interval."
        ))
        self.stdout.write("Press Ctrl+C to stop safely.")

        summary = {"readings_generated": 0, "missing_readings": 0,
                   "transformer_readings": 0, "total_consumption": 0}
        interrupted = False
        try:
            for cycle in range(1, cycles + 1):
                result = simulate_cycle(
                    meters=meters,
                    interval_hours=options["interval_hours"],
                    scenario_map=scenario_map,
                    reading_time=timezone.now(),
                    extra_loss_percent=options["extra_loss"],
                    seed=(options["seed"] or 0) + cycle,
                )
                summary["readings_generated"] += result["readings_generated"]
                summary["missing_readings"] += result["missing_readings"]
                summary["transformer_readings"] += result["transformer_readings"]
                summary["total_consumption"] += result["total_consumption"]
                self.stdout.write(
                    f"Cycle {cycle}/{cycles}: {result['readings_generated']} readings, "
                    f"{result['missing_readings']} missing, "
                    f"{result['transformer_readings']} transformer readings, "
                    f"{result['total_consumption']} kWh."
                )
                if cycle < cycles and options["interval"] > 0:
                    time.sleep(options["interval"])
        except KeyboardInterrupt:
            interrupted = True
            self.stdout.write(self.style.WARNING("\nSimulation interrupted safely."))

        self.stdout.write(self.style.SUCCESS(
            f"Simulation finished: {summary['readings_generated']} readings, "
            f"{summary['missing_readings']} missing, "
            f"{summary['transformer_readings']} transformer readings, "
            f"{summary['total_consumption']} kWh consumed."
        ))

        if not options["no_detection"] and not interrupted:
            self.stdout.write("Running predictions and alert detection...")
            try:
                outcome = theft_detector.run_detection(period_hours=24 * max(1, cycles))
                self.stdout.write(self.style.SUCCESS(
                    f"Predictions: {outcome['predictions']} "
                    f"({outcome['suspicious']} suspicious). "
                    f"Alerts: abnormal={outcome['abnormal_alerts']}, "
                    f"offline={outcome['offline_alerts']}, "
                    f"transformer={outcome['transformer_alerts']}."
                ))
                for error in outcome["errors"][:3]:
                    self.stdout.write(self.style.WARNING(error))
            except Exception as exc:
                self.stdout.write(self.style.WARNING(
                    f"Detection skipped: {exc}. Train the model first if needed."
                ))
