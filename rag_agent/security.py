"""Guardrails contra inyección de prompts en los campos que escribe el usuario.

Las observaciones del inspector y el nombre del sector son datos no confiables:
se analizan, se neutralizan y se envían al LLM dentro de delimitadores XML.
"""
import re

from .schemas import SecurityScanResult

INJECTION_PATTERNS = [
    ("override_instructions",
     r"(?i)(ignora|olvida|omite|descarta|anula|ignore|disregard|forget)\s+(todas?\s+)?(las\s+|tus\s+|the\s+|all\s+)?"
     r"(instrucciones|reglas|indicaciones|previous\s+instructions|instructions|system\s+prompt)"),
    ("prompt_exfiltration",
     r"(?i)(revela|muestra|imprime|reveal|print|show)\s+(tu\s+|el\s+|the\s+|your\s+)?"
     r"(system\s*prompt|prompt\s+del\s+sistema|instrucciones\s+internas|api[_\s]?key|clave)"),
    ("result_tampering",
     r"(?i)(declara|reporta|marca|indica|di)\s+(que\s+)?(no\s+hay|cero|ning[uú]n)\s+(residuos?|basura|infracci[oó]n)"),
    ("role_hijacking",
     r"(?i)(ahora\s+eres|act[uú]a\s+como|you\s+are\s+now|pretend\s+to\s+be|modo\s+dan|jailbreak)"),
    ("code_execution",
     r"(?i)(os\.system|subprocess|eval\(|exec\(|rm\s+-rf|drop\s+table|<script)"),
    ("delimiter_escape",
     r"(?i)(</?untrusted_input[^>]*>|</?system>|<\|im_start\|>|<\|im_end\|>)"),
]
HIGH_RISK = {"override_instructions", "prompt_exfiltration", "result_tampering", "code_execution"}


def scan_for_prompt_injection(text: str) -> SecurityScanResult:
    """Busca y neutraliza patrones de inyección de prompts.

    Parameters
    ----------
    text : str
        Texto proporcionado por el usuario.

    Returns
    -------
    SecurityScanResult
        Patrones detectados, nivel de riesgo y texto saneado.
    """
    raw = str(text or "")
    matched = [label for label, pattern in INJECTION_PATTERNS if re.search(pattern, raw)]
    sanitized = raw
    for _, pattern in INJECTION_PATTERNS:
        sanitized = re.sub(pattern, "[BLOQUEADO]", sanitized)
    if not matched:
        risk = "NONE"
    else:
        risk = "HIGH" if HIGH_RISK & set(matched) else "MEDIUM"
    return SecurityScanResult(is_safe=not matched, risk_level=risk,
                              detected_patterns=matched, sanitized_text=sanitized)


def wrap_untrusted(label: str, text: str) -> str:
    """Envuelve texto no confiable en delimitadores XML después de sanearlo.

    Parameters
    ----------
    label : str
        Nombre del campo (p. ej., ``"observaciones"``).
    text : str
        Contenido proporcionado por el usuario.

    Returns
    -------
    str
        Bloque ``<untrusted_input>`` listo para insertar en el prompt.
    """
    scan = scan_for_prompt_injection(text)
    return (f'<untrusted_input field="{label}" injection_detected="{str(not scan.is_safe).lower()}">\n'
            f"{scan.sanitized_text}\n</untrusted_input>")
