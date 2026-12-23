from collections import Counter

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import LoginView
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.text import slugify

from . import compliance_config as cfg
from .assessment import create_report
from .forms import AssessmentForm, LoginForm, RegistrationForm
from .ml.features import NUMERIC_NAMES, TIER_LABELS
from .ml.predictor import ModelsMissing, model_metrics
from .models import GovernanceReport
from .pdf import build_report_pdf
from .rules import rules_table, sigmoid


def visible_reports(user):
    qs = GovernanceReport.objects.select_related("owner")
    return qs if user.is_staff else qs.filter(owner=user)


def get_report_for(user, pk):
    report = get_object_or_404(GovernanceReport.objects.select_related("owner"), pk=pk)
    if not (user.is_staff or report.owner_id == user.id):
        raise Http404
    return report


class GovernanceLoginView(LoginView):
    authentication_form = LoginForm
    template_name = "registration/login.html"
    redirect_authenticated_user = True


def register(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    form = RegistrationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Registration received. An administrator must activate your account "
                                  "before you can log in.")
        return redirect("login")
    return render(request, "registration/register.html", {"form": form})


@login_required
def dashboard(request):
    reports = visible_reports(request.user)
    counts = Counter(reports.values_list("risk_tier", flat=True))
    tiers = [{"label": label, "count": counts.get(i, 0), "css": label.lower()} for i, label in enumerate(TIER_LABELS)]
    return render(request, "riskapp/dashboard.html", {
        "recent": reports[:5], "total": reports.count(), "tiers": tiers, "metrics": model_metrics(),
    })


@login_required
def assess(request):
    form = AssessmentForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        d = form.cleaned_data
        inputs = {"domain": d["domain"], **{n: d[n] for n in NUMERIC_NAMES}}
        try:
            report = create_report(request.user, d["system_name"], inputs,
                                   prohibited=d["prohibited_practice"], description=d["description"])
        except ModelsMissing as exc:
            messages.error(request, str(exc))
        else:
            return redirect("assessment_result", pk=report.pk)
    return render(request, "riskapp/assess.html", {"form": form, "prohibited": cfg.PROHIBITED_PRACTICE})


@login_required
def assessment_result(request, pk):
    return render(request, "riskapp/result.html", {"report": get_report_for(request.user, pk)})


def compliance_rules(request):
    return render(request, "riskapp/rules.html", {
        "rules": rules_table(), "bias": cfg.BIAS, "base_prob": round(sigmoid(cfg.BIAS), 3),
        "all_prob": round(sigmoid(cfg.BIAS + sum(r["weight"] for r in cfg.RULES)), 3),
        "prohibited": cfg.PROHIBITED_PRACTICE, "rule_count": len(cfg.RULES),
    })


@login_required
def report_list(request):
    return render(request, "riskapp/report_list.html", {"reports": visible_reports(request.user)})


@login_required
def report_detail(request, pk):
    return render(request, "riskapp/report_detail.html", {"report": get_report_for(request.user, pk)})


@login_required
def report_pdf(request, pk):
    report = get_report_for(request.user, pk)
    response = HttpResponse(build_report_pdf(report), content_type="application/pdf")
    name = slugify(report.system_name) or "report"
    response["Content-Disposition"] = f'attachment; filename="governance-report-{report.pk}-{name}.pdf"'
    return response
