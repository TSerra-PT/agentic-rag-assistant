import structlog
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from app.config import Settings

log = structlog.get_logger(__name__)


def setup_telemetry(settings: Settings) -> None:
    """Install a tracer provider.

    Spans are always created so the agent and retrieval paths stay instrumented.
    They are exported only when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set
    (for example ``http://localhost:4318/v1/traces``).
    """

    provider = TracerProvider(resource=Resource.create({"service.name": settings.otel_service_name}))
    if settings.otel_exporter_otlp_endpoint:
        try:
            exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            log.info("otel_exporter_enabled", endpoint=settings.otel_exporter_otlp_endpoint)
        except Exception:
            log.warning("otel_exporter_disabled", exc_info=True)
    trace.set_tracer_provider(provider)


def get_tracer(name: str) -> trace.Tracer:
    return trace.get_tracer(name)
