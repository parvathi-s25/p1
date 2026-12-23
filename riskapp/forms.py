from django import forms
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.models import User

from .ml.features import COMPLIANCE_CONTROLS, NUMERIC_NAMES, RISK_DIMENSIONS
from .models import GovernanceReport


class RegistrationForm(UserCreationForm):
    email = forms.EmailField(required=True)
    first_name = forms.CharField(max_length=150, required=False, label="Full name")

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username", "first_name", "email")

    def save(self, commit=True):
        user = super().save(commit=False)
        user.email = self.cleaned_data["email"]
        user.is_active = False  # an administrator must activate the account
        if commit:
            user.save()
        return user


class LoginForm(AuthenticationForm):
    error_messages = {
        **AuthenticationForm.error_messages,
        "inactive": "Your account is awaiting activation by an administrator.",
    }


class AssessmentForm(forms.ModelForm):
    class Meta:
        model = GovernanceReport
        fields = ["system_name", "description", "domain", *NUMERIC_NAMES, "prohibited_practice"]
        widgets = {
            "description": forms.Textarea(attrs={"rows": 2, "placeholder": "Optional: what the system does"}),
            "system_name": forms.TextInput(attrs={"placeholder": "e.g. Sepsis early-warning model"}),
            **{n: forms.NumberInput(attrs={"type": "range", "min": 0, "max": 100, "step": 1, "class": "slider"})
               for n in NUMERIC_NAMES},
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for n in NUMERIC_NAMES:  # 0-100 validation comes from the model field validators
            self.fields[n].initial = 50
            self.fields[n].required = True  # also for the compliance controls, which are nullable in the DB

    @property
    def slider_fields(self):
        return [self[n] for n in RISK_DIMENSIONS]

    @property
    def control_fields(self):
        return [self[n] for n in COMPLIANCE_CONTROLS]
