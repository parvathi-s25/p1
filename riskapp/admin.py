from django.contrib import admin, messages
from django.contrib.auth.admin import UserAdmin
from django.contrib.auth.models import User

from .models import GovernanceReport

admin.site.site_header = "AI Risk Governance - administration"


@admin.action(description="Activate selected accounts")
def activate_users(modeladmin, request, queryset):
    n = queryset.filter(is_active=False).update(is_active=True)
    modeladmin.message_user(request, f"{n} account(s) activated.", messages.SUCCESS)


@admin.action(description="Deactivate selected accounts")
def deactivate_users(modeladmin, request, queryset):
    n = queryset.exclude(pk=request.user.pk).filter(is_active=True).update(is_active=False)
    modeladmin.message_user(request, f"{n} account(s) deactivated.", messages.SUCCESS)


admin.site.unregister(User)


@admin.register(User)
class GovernanceUserAdmin(UserAdmin):
    list_display = ("username", "email", "first_name", "is_active", "is_staff", "date_joined")
    list_filter = ("is_active", "is_staff", "is_superuser")
    ordering = ("is_active", "-date_joined")  # accounts awaiting activation first
    actions = [activate_users, deactivate_users]


@admin.register(GovernanceReport)
class GovernanceReportAdmin(admin.ModelAdmin):
    list_display = ("system_name", "domain", "risk_tier", "violation_probability", "prohibited_practice",
                    "owner", "created_at")
    list_filter = ("risk_tier", "domain", "prohibited_practice")
    search_fields = ("system_name", "owner__username")
    readonly_fields = ("rf_probs", "resnet_probs", "ensemble_probs", "model_tier", "risk_tier", "fired_rules",
                       "rule_logit", "violation_probability", "shap_drivers", "summary", "summary_source",
                       "model_info", "created_at")
