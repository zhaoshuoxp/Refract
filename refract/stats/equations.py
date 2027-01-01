"""The models offered for new curve fits and standard curves: each a
definition in Prism's equation syntax with its parameters, the rules for
their automatic initial values and default constraints (the vocabulary of
Prism's stored equations, E-stats8b). Names are our own wording.
"""

from __future__ import annotations

import copy

from .equation import parts


def _eq(name: str, definition: str, params: list[str], rules: dict[str, tuple[float, str]],
        constraints: dict | None = None, transforms: list | None = None, min_x: str = "MIN_X") -> dict:
    # the parameters in the order the definition first uses them: Prism 11.1 mixed up the names of two
    # parameters stored in another order (a competition and a two-site curve, verified)
    definition = definition.replace("\n", "\r\n") + "\r\n"  # Prism's line ends
    return {"name": name, "definition": definition, "tip": "", "description": "",
            "parameters": params, "intermediateVariables": parts(definition)[1], "defaultMinCurveX": min_x,
            "initialValueRules": {p: {"value": v, "rule": r} for p, (v, r) in rules.items()},
            "defaultConstraints": dict(constraints or {}), "transforms": list(transforms or [])}


_POS = {"type": "GREATER", "value": 0.0}
_EC50 = {"name": "EC50", "definition": "10^LogEC50", "ciMethod": "ASYMMETRICAL"}
_SPAN = {"name": "Span", "definition": "Top-Bottom", "ciMethod": "SYMMETRICAL"}

EQUATIONS: dict[str, dict] = {
    "line": _eq("Straight line", "Y=YIntercept + Slope*X", ["YIntercept", "Slope"],
                {"YIntercept": (1.0, "VALUE"), "Slope": (1.0, "(YMAX-YMIN)/(XMAX-XMIN)")}),
    "quadratic": _eq("Second-order polynomial", "Y=B0 + B1*X + B2*X^2", ["B0", "B1", "B2"],
                     {"B0": (1.0, "VALUE"), "B1": (1.0, "VALUE"), "B2": (1.0, "VALUE")}),
    "log_3p": _eq("Dose-response, log(dose), standard slope (3 parameters)",
                  "Y=Bottom + (Top-Bottom)/(1+10^((LogEC50-X)))", ["Bottom", "Top", "LogEC50"],
                  {"Bottom": (1.0, "*YMIN"), "Top": (1.0, "*YMAX"), "LogEC50": (1.0, "X_AT_YMID")},
                  transforms=[_EC50, _SPAN]),
    "log_4p": _eq("Dose-response, log(dose), variable slope (4 parameters)",
                  "Y=Bottom + (Top-Bottom)/(1+10^((LogEC50-X)*HillSlope))", ["Bottom", "Top", "LogEC50", "HillSlope"],
                  {"Bottom": (1.0, "*YMIN"), "Top": (1.0, "*YMAX"), "LogEC50": (1.0, "X_AT_YMID"),
                   "HillSlope": (1.0, "SIGN(YatXMax - YatXMin)")}, transforms=[_EC50, _SPAN]),
    "binding": _eq("One-site binding (hyperbola)", "Y=Bmax*X/(Kd+X)", ["Bmax", "Kd"],
                   {"Bmax": (1.0, "*YMAX"), "Kd": (0.3, "*XMID")}, {"Bmax": _POS, "Kd": _POS}, min_x="X=0"),
    "decay": _eq("One-phase exponential decay", "Y=(Y0 - Plateau)*exp(-K*X) + Plateau", ["Y0", "Plateau", "K"],
                 {"Y0": (1.0, "*YMAX"), "Plateau": (1.0, "*YMIN"), "K": (1.0, "/X_AT_YMID")}, {"K": _POS},
                 [{"name": "HalfLife", "definition": "ln(2)/K", "ciMethod": "ASYMMETRICAL"},
                  {"name": "Tau", "definition": "1/K", "ciMethod": "ASYMMETRICAL"},
                  {"name": "Span", "definition": "Y0-Plateau", "ciMethod": "SYMMETRICAL"}], min_x="X=0"),
    "gaussian": _eq("Gaussian", "Y=(AREA/(SD*(2*pi)^0.5))*exp(-0.5*((X-Mean)/SD)^2)", ["AREA", "SD", "Mean"],
                    {"AREA": (0.2, "(YMAX-YMIN)*(XMAX-XMIN)"), "SD": (0.2, "*(XMAX-XMIN)"), "Mean": (1.0, "*XMID")}),
}

# the rules Prism's stored equations use for automatic initial values: {rule: what it means}
RULES = {"VALUE": "the value itself", "*YMAX": "times the largest Y", "*YMIN": "times the smallest Y",
         "*XMID": "times the middle of the X range", "*(XMAX-XMIN)": "times the X range",
         "X_AT_YMID": "X where Y is halfway", "/X_AT_YMID": "divided by the X where Y is halfway",
         "(YMAX-YMIN)/(XMAX-XMIN)": "Y range / X range", "(YMAX-YMIN)*(XMAX-XMIN)": "Y range x X range",
         "SIGN(YatXMax - YatXMin)": "1 when Y rises with X, -1 when it falls"}

# more models, from their published formulas, by the kind of data they describe
_CONST = lambda v: {"type": "CONST", "value": float(v)}
_TOP, _BOTTOM = (1.0, "*YMAX"), (1.0, "*YMIN")
_MID, _HILL = (1.0, "X_AT_YMID"), (1.0, "SIGN(YatXMax - YatXMin)")
_ONE, _RATE, _SLOPE = (1.0, "VALUE"), (1.0, "/X_AT_YMID"), (1.0, "(YMAX-YMIN)/(XMAX-XMIN)")
_HALF_LIFE = {"name": "HalfLife", "definition": "ln(2)/K", "ciMethod": "ASYMMETRICAL"}
_TAU = {"name": "Tau", "definition": "1/K", "ciMethod": "ASYMMETRICAL"}
_BINDING = {"Bmax": _TOP, "Kd": (0.3, "*XMID")}
_X0 = {"min_x": "X=0"}

LIBRARY: dict[str, dict[str, dict]] = {
    "Lines": {
        "origin": _eq("Straight line through the origin", "Y=Slope*X", ["Slope"], {"Slope": _SLOPE}, **_X0),
        "cubic": _eq("Third-order polynomial", "Y=B0 + B1*X + B2*X^2 + B3*X^3", ["B0", "B1", "B2", "B3"],
                     {b: _ONE for b in ("B0", "B1", "B2", "B3")}),
        "quartic": _eq("Fourth-order polynomial", "Y=B0 + B1*X + B2*X^2 + B3*X^3 + B4*X^4", ["B0", "B1", "B2", "B3", "B4"],
                       {b: _ONE for b in ("B0", "B1", "B2", "B3", "B4")}),
        "centered": _eq("Second-order polynomial about the mean X", "XC=X-XMean\nY=B0 + B1*XC + B2*XC^2",
                        ["XMean", "B0", "B1", "B2"], {"XMean": (1.0, "*XMID"), "B0": _ONE, "B1": _ONE, "B2": _ONE},
                        {"XMean": _CONST(0)}),
        "segments": _eq("Two straight lines that meet at X0", "Y1=Intercept1 + Slope1*X\nYat=Intercept1 + Slope1*X0\n"
                        "Y2=Yat + Slope2*(X-X0)\nY=IF(X<X0, Y1, Y2)", ["Intercept1", "Slope1", "X0", "Slope2"],
                        {"Intercept1": _BOTTOM, "Slope1": _SLOPE, "X0": (1.0, "*XMID"), "Slope2": (0.0, "VALUE")}),
        "semilog_x": _eq("Line on a logarithmic X axis", "Y=YIntercept + Slope*LOG(X)", ["YIntercept", "Slope"],
                         {"YIntercept": _ONE, "Slope": _ONE}),
        "semilog_y": _eq("Line on a logarithmic Y axis", "Y=10^(YIntercept + Slope*X)", ["YIntercept", "Slope"],
                         {"YIntercept": (0.0, "VALUE"), "Slope": (0.0, "VALUE")}),
        "power": _eq("Power law (a line on two logarithmic axes)", "Y=A*X^B", ["A", "B"],
                     {"A": _SLOPE, "B": _ONE}, **_X0)},
    "Exponential": {
        "decay2": _eq("Two-phase decay", "SpanFast=(Y0-Plateau)*PercentFast*0.01\nSpanSlow=(Y0-Plateau)*(100-PercentFast)*0.01\n"
                      "Y=Plateau + SpanFast*EXP(-KFast*X) + SpanSlow*EXP(-KSlow*X)",
                      ["Y0", "Plateau", "PercentFast", "KFast", "KSlow"],
                      {"Y0": _TOP, "Plateau": _BOTTOM, "PercentFast": (50.0, "VALUE"), "KFast": (5.0, "/X_AT_YMID"),
                       "KSlow": (0.5, "/X_AT_YMID")}, {"KFast": _POS, "KSlow": _POS}, [
                          {"name": "HalfLifeFast", "definition": "ln(2)/KFast", "ciMethod": "ASYMMETRICAL"},
                          {"name": "HalfLifeSlow", "definition": "ln(2)/KSlow", "ciMethod": "ASYMMETRICAL"}], **_X0),
        "assoc": _eq("One-phase association", "Y=Y0 + (Plateau-Y0)*(1-EXP(-K*X))", ["Y0", "Plateau", "K"],
                     {"Y0": _BOTTOM, "Plateau": _TOP, "K": _RATE}, {"K": _POS}, [_HALF_LIFE, _TAU], **_X0),
        "assoc2": _eq("Two-phase association", "SpanFast=(Plateau-Y0)*PercentFast*0.01\n"
                      "SpanSlow=(Plateau-Y0)*(100-PercentFast)*0.01\n"
                      "Y=Y0 + SpanFast*(1-EXP(-KFast*X)) + SpanSlow*(1-EXP(-KSlow*X))",
                      ["Plateau", "Y0", "PercentFast", "KFast", "KSlow"],
                      {"Y0": _BOTTOM, "Plateau": _TOP, "PercentFast": (50.0, "VALUE"), "KFast": (5.0, "/X_AT_YMID"),
                       "KSlow": (0.5, "/X_AT_YMID")}, {"KFast": _POS, "KSlow": _POS}, **_X0),
        "lag_decay": _eq("Plateau, then one-phase decay from X0", "Y=IF(X<X0, Y0, Plateau + (Y0-Plateau)*EXP(-K*(X-X0)))",
                         ["X0", "Y0", "Plateau", "K"], {"X0": (0.25, "*XMID"), "Y0": _TOP, "Plateau": _BOTTOM, "K": _RATE},
                         {"K": _POS}, [_HALF_LIFE], **_X0),
        "lag_assoc": _eq("Plateau, then one-phase association from X0",
                         "Y=IF(X<X0, Y0, Y0 + (Plateau-Y0)*(1-EXP(-K*(X-X0))))", ["X0", "Y0", "Plateau", "K"],
                         {"X0": (0.25, "*XMID"), "Y0": _BOTTOM, "Plateau": _TOP, "K": _RATE}, {"K": _POS}, [_HALF_LIFE], **_X0)},
    "Growth": {
        "growth": _eq("Exponential growth", "Y=Y0*EXP(K*X)", ["Y0", "K"], {"Y0": _BOTTOM, "K": _RATE}, {"Y0": _POS}, [
            {"name": "DoublingTime", "definition": "ln(2)/K", "ciMethod": "ASYMMETRICAL"}], **_X0),
        "growth_plateau": _eq("Exponential growth to a plateau", "Y=YM - (YM-Y0)*EXP(-K*X)", ["YM", "Y0", "K"],
                              {"YM": _TOP, "Y0": _BOTTOM, "K": _RATE}, {"K": _POS}, **_X0),
        "logistic_growth": _eq("Logistic growth", "Y=YM*Y0/((YM-Y0)*EXP(-K*X) + Y0)", ["YM", "Y0", "K"],
                               {"YM": _TOP, "Y0": _BOTTOM, "K": _RATE}, {"YM": _POS, "Y0": _POS, "K": _POS}, **_X0),
        "gompertz": _eq("Gompertz growth", "Y=YM*(Y0/YM)^EXP(-K*X)", ["YM", "Y0", "K"],
                        {"YM": _TOP, "Y0": _BOTTOM, "K": _RATE}, {"YM": _POS, "Y0": _POS, "K": _POS}, **_X0)},
    "Dose-response": {
        "log_norm": _eq("log(dose), response from 0 to 100, standard slope", "Y=100/(1+10^(LogEC50-X))", ["LogEC50"],
                        {"LogEC50": _MID}, transforms=[_EC50]),
        "log_norm_slope": _eq("log(dose), response from 0 to 100, variable slope", "Y=100/(1+10^((LogEC50-X)*HillSlope))",
                              ["LogEC50", "HillSlope"], {"LogEC50": _MID, "HillSlope": _HILL}, transforms=[_EC50]),
        "log_inhib": _eq("log(inhibitor), standard slope (3 parameters)", "Y=Bottom + (Top-Bottom)/(1+10^(X-LogIC50))",
                         ["Bottom", "Top", "LogIC50"], {"Bottom": _BOTTOM, "Top": _TOP, "LogIC50": _MID}, transforms=[
                             {"name": "IC50", "definition": "10^LogIC50", "ciMethod": "ASYMMETRICAL"}, _SPAN]),
        "log_5p": _eq("log(dose), asymmetrical (5 parameters)",
                      "LogXb=LogEC50 + (1/HillSlope)*LOG((2^(1/S))-1)\nY=Bottom + (Top-Bottom)/((1+10^((LogXb-X)*HillSlope))^S)",
                      ["LogEC50", "HillSlope", "S", "Bottom", "Top"],
                      {"LogEC50": _MID, "HillSlope": _HILL, "S": _ONE, "Bottom": _BOTTOM, "Top": _TOP}, {"S": _POS}, [_EC50]),
        "log_biphasic": _eq("log(dose), two sites", "Span=Top-Bottom\nSection1=Span*Frac/(1+10^((LogEC50_1-X)*nH1))\n"
                            "Section2=Span*(1-Frac)/(1+10^((LogEC50_2-X)*nH2))\nY=Bottom + Section1 + Section2",
                            ["Top", "Bottom", "Frac", "LogEC50_1", "nH1", "LogEC50_2", "nH2"],
                            {"Bottom": _BOTTOM, "Top": _TOP, "Frac": (0.5, "VALUE"), "LogEC50_1": (1.1, "*XMID"),
                             "nH1": _HILL, "LogEC50_2": (0.9, "*XMID"), "nH2": _HILL},
                            {"nH1": _CONST(1), "nH2": _CONST(1)}),
        "log_bell": _eq("log(dose), bell-shaped", "Rise=(Top-Bottom1)/(1+10^((LogEC50_1-X)*nH1))\n"
                        "Fall=(Top-Bottom2)/(1+10^((X-LogEC50_2)*nH2))\nY=Bottom1 + Rise + Fall - (Top-Bottom2)",
                        ["Top", "Bottom1", "LogEC50_1", "nH1", "Bottom2", "LogEC50_2", "nH2"],
                        {"Bottom1": _BOTTOM, "Bottom2": _BOTTOM, "Top": _TOP,
                         "LogEC50_1": (1.1, "*XMID"), "nH1": _ONE, "LogEC50_2": (0.9, "*XMID"),
                         "nH2": _ONE}, {"nH1": _CONST(1), "nH2": _CONST(1)}),
        "log_ecf": _eq("log(dose), any effective concentration (ECF)", "LogEC50=LogECF - (1/HillSlope)*LOG(F/(100-F))\n"
                       "Y=Bottom + (Top-Bottom)/(1+10^((LogEC50-X)*HillSlope))", ["LogECF", "HillSlope", "F", "Bottom", "Top"],
                       {"LogECF": _MID, "HillSlope": _HILL, "F": (80.0, "VALUE"), "Bottom": _BOTTOM, "Top": _TOP},
                       {"F": _CONST(80)}, [{"name": "ECF", "definition": "10^LogECF", "ciMethod": "ASYMMETRICAL"}]),
        "dose_3p": _eq("dose (not its log), standard slope (3 parameters)", "Y=Bottom + X*(Top-Bottom)/(EC50+X)",
                       ["Bottom", "Top", "EC50"], {"Bottom": _BOTTOM, "Top": _TOP, "EC50": _MID}, {"EC50": _POS}, [_SPAN], **_X0),
        "dose_4p": _eq("dose (not its log), variable slope (4 parameters)",
                       "Y=Bottom + (X^HillSlope)*(Top-Bottom)/(X^HillSlope + EC50^HillSlope)",
                       ["Bottom", "HillSlope", "Top", "EC50"], {"Bottom": _BOTTOM, "Top": _TOP, "EC50": _MID, "HillSlope": _ONE},
                       {"EC50": _POS}, [_SPAN], **_X0),
        "inhib_4p": _eq("inhibitor (not its log), variable slope (4 parameters)",
                        "Y=Bottom + (Top-Bottom)/(1+(IC50/X)^HillSlope)", ["Bottom", "Top", "IC50", "HillSlope"],
                        {"Bottom": _BOTTOM, "Top": _TOP, "IC50": _MID, "HillSlope": (-1.0, "VALUE")}, {"IC50": _POS}, [_SPAN])},
    "Binding": {
        "bind_hill": _eq("One site with a Hill slope", "Y=Bmax*X^h/(Kd^h + X^h)", ["Bmax", "h", "Kd"],
                         {**_BINDING, "h": _ONE}, {"Bmax": _POS, "Kd": _POS}, **_X0),
        "bind_total": _eq("One site, total binding", "Y=Bmax*X/(Kd+X) + NS*X + Background", ["Bmax", "Kd", "NS", "Background"],
                          {**_BINDING, "NS": _SLOPE, "Background": _BOTTOM},
                          {"Bmax": _POS, "Kd": _POS, "NS": _POS}, **_X0),
        "bind_both": _eq("One site, total (data set A) and nonspecific (B) binding together",
                         "Specific=Bmax*X/(Kd+X)\nNonspecific=NS*X + Background\n<A>Y=Specific + Nonspecific\n<B>Y=Nonspecific",
                         ["Bmax", "Kd", "NS", "Background"], {**_BINDING, "NS": _SLOPE, "Background": _BOTTOM},
                         {"Bmax": _POS, "Kd": _POS, "NS": {"type": "SHARE", "value": "undefined"},
                          "Background": {"type": "SHARE", "value": "undefined"}}, **_X0),
        "bind_two": _eq("Two sites, specific binding", "Y=BmaxHi*X/(KdHi+X) + BmaxLo*X/(KdLo+X)", ["BmaxHi", "KdHi", "BmaxLo", "KdLo"],
                        {"BmaxHi": (0.5, "*YMAX"), "KdHi": (0.1, "*XMID"), "BmaxLo": (0.5, "*YMAX"), "KdLo": (1.0, "*XMID")},
                        {n: _POS for n in ("BmaxHi", "KdHi", "BmaxLo", "KdLo")}, **_X0),
        "compete": _eq("Competition for one site, log(IC50)", "Y=Bottom + (Top-Bottom)/(1+10^(X-LogIC50))",
                       ["Bottom", "Top", "LogIC50"], {"Top": _TOP, "Bottom": _BOTTOM, "LogIC50": _MID}, transforms=[
                           {"name": "IC50", "definition": "10^LogIC50", "ciMethod": "ASYMMETRICAL"}]),
        "compete_ki": _eq("Competition for one site, Ki", "LogEC50=LOG(10^LogKi*(1+HotNM/HotKdNM))\n"
                          "Y=Bottom + (Top-Bottom)/(1+10^(X-LogEC50))", ["LogKi", "HotNM", "HotKdNM", "Bottom", "Top"],
                          {"Top": _TOP, "Bottom": _BOTTOM, "LogKi": _MID, "HotNM": _ONE, "HotKdNM": _ONE},
                          {"HotNM": _CONST(1), "HotKdNM": _CONST(1)}, [
                              {"name": "Ki", "definition": "10^LogKi", "ciMethod": "ASYMMETRICAL"}]),
        "off_rate": _eq("Dissociation", "Y=(Y0-NS)*EXP(-Koff*X) + NS", ["Y0", "NS", "Koff"],
                        {"Y0": _TOP, "NS": _BOTTOM, "Koff": _RATE}, {"Koff": _POS}, [
                            {"name": "HalfLife", "definition": "ln(2)/Koff", "ciMethod": "ASYMMETRICAL"}], **_X0),
        "on_rate": _eq("Association at one concentration (Hotnm, in nM)",
                       "Kd=Koff/Kon\nL=Hotnm*1e-9\nKob=Kon*L + Koff\nOccupancy=L/(L+Kd)\nYmax=Occupancy*Bmax\n"
                       "Y=Ymax*(1-EXP(-Kob*X))", ["Koff", "Kon", "Hotnm", "Bmax"],
                       {"Hotnm": _ONE, "Koff": (0.1, "/X_AT_YMID"), "Kon": (1e8, "/X_AT_YMID"), "Bmax": (2.0, "*YMAX")},
                       {"Hotnm": _CONST(1), "Koff": _CONST(0.01), "Kon": _POS}, **_X0)},
    "Enzyme kinetics": {
        "michaelis": _eq("Michaelis-Menten", "Y=Vmax*X/(Km+X)", ["Vmax", "Km"], {"Vmax": _TOP, "Km": (0.3, "*XMID")},
                         {"Vmax": _POS, "Km": _POS}, **_X0),
        "kcat": _eq("Michaelis-Menten with kcat", "Y=Et*kcat*X/(Km+X)", ["Et", "kcat", "Km"],
                    {"Et": _ONE, "kcat": _TOP, "Km": (0.3, "*XMID")}, {"Et": _CONST(1), "kcat": _POS, "Km": _POS}, [
                        {"name": "Vmax", "definition": "Et*kcat", "ciMethod": "SYMMETRICAL"}], **_X0),
        "sigmoid_v": _eq("Allosteric sigmoidal", "Y=Vmax*X^h/(Khalf^h + X^h)", ["Vmax", "h", "Khalf"],
                         {"Vmax": _TOP, "h": _ONE, "Khalf": _MID}, {"Vmax": _POS, "Khalf": _POS}, [
                             {"name": "Kprime", "definition": "Khalf^h", "ciMethod": "ASYMMETRICAL"}], **_X0),
        "substrate_inhib": _eq("Substrate inhibition", "Y=Vmax*X/(Km + X*(1+X/Ki))", ["Vmax", "Km", "Ki"],
                               {"Vmax": (2.0, "*YMAX"), "Km": (0.2, "*XMID"), "Ki": (2.0, "*XMID")},
                               {"Vmax": _POS, "Km": _POS, "Ki": _POS}, **_X0),
        "morrison": _eq("Tight inhibition (Morrison)", "Q=Ki*(1+(S/Km))\n"
                        "Y=V0*(1-((((Et+X+Q)-(((Et+X+Q)^2)-4*Et*X)^0.5))/(2*Et)))", ["Ki", "S", "Km", "V0", "Et"],
                        {"V0": _TOP, "Et": (0.1, "*XMID"), "Ki": (0.1, "*XMID"), "S": _ONE, "Km": _ONE},
                        {"Et": _POS, "Ki": _POS, "S": _CONST(1), "Km": _CONST(1)}, **_X0)},
    "Peaks and waves": {
        "gauss_amp": _eq("Gaussian by its height", "Y=Amplitude*EXP(-0.5*((X-Mean)/SD)^2)", ["Amplitude", "Mean", "SD"],
                         {"Amplitude": _TOP, "Mean": (1.0, "*XMID"), "SD": (0.2, "*(XMAX-XMIN)")}),
        "gauss_two": _eq("Sum of two Gaussians", "One=Amplitude1*EXP(-0.5*((X-Mean1)/SD1)^2)\n"
                         "Two=Amplitude2*EXP(-0.5*((X-Mean2)/SD2)^2)\nY=One + Two",
                         ["Amplitude1", "Mean1", "SD1", "Amplitude2", "Mean2", "SD2"],
                         {"Amplitude1": _TOP, "Mean1": (0.5, "*XMID"), "SD1": (0.1, "*(XMAX-XMIN)"),
                          "Amplitude2": _TOP, "Mean2": (1.5, "*XMID"), "SD2": (0.1, "*(XMAX-XMIN)")}),
        "gauss_log": _eq("Lognormal", "Y=(A/X)*EXP(-0.5*(LN(X/GeoMean)/LN(GeoSD))^2)", ["A", "GeoMean", "GeoSD"],
                         {"A": (1.0, "(YMAX-YMIN)*(XMAX-XMIN)"), "GeoMean": (1.0, "*XMID"), "GeoSD": (2.0, "VALUE")},
                         {"GeoMean": _POS, "GeoSD": {"type": "GREATER", "value": 1.0}}),
        "gauss_cum": _eq("Cumulative Gaussian (percents)", "Z=(X-Mean)/SD\nY=Top*ZDIST(Z)", ["Mean", "SD", "Top"],
                         {"Top": (100.0, "VALUE"), "Mean": _MID, "SD": (0.2, "*(XMAX-XMIN)")}, {"Top": _CONST(100)}),
        "lorentz": _eq("Lorentzian", "Y=Amplitude/(1+((X-Center)/Width)^2)", ["Amplitude", "Center", "Width"],
                       {"Amplitude": _TOP, "Center": (1.0, "*XMID"), "Width": (0.1, "*(XMAX-XMIN)")}),
        "sine": _eq("Sine wave about zero", "Y=Amplitude*SIN((2*PI*X/Wavelength)+PhaseShift)",
                    ["Amplitude", "Wavelength", "PhaseShift"],
                    {"Amplitude": (0.5, "*YMAX"), "Wavelength": (0.5, "*(XMAX-XMIN)"), "PhaseShift": (0.0, "VALUE")},
                    {"Amplitude": _POS, "Wavelength": _POS}, [
                        {"name": "Frequency", "definition": "1/Wavelength", "ciMethod": "ASYMMETRICAL"}]),
        "sine_base": _eq("Sine wave about a baseline", "Y=Amplitude*SIN((2*PI*X/Wavelength)+PhaseShift) + Baseline",
                         ["Amplitude", "Wavelength", "PhaseShift", "Baseline"],
                         {"Amplitude": (0.5, "*YMAX"), "Wavelength": (0.5, "*(XMAX-XMIN)"),
                          "PhaseShift": (0.0, "VALUE"), "Baseline": (0.5, "*YMAX")}, {"Amplitude": _POS, "Wavelength": _POS}),
        "sine_damped": _eq("Damped sine wave", "Y=Amplitude*EXP(-K*X)*SIN((2*PI*X/Wavelength)+PhaseShift)",
                           ["Amplitude", "K", "Wavelength", "PhaseShift"],
                           {"Amplitude": (0.5, "*YMAX"), "K": (0.5, "/X_AT_YMID"), "Wavelength": (0.5, "*(XMAX-XMIN)"),
                            "PhaseShift": (0.0, "VALUE")}, {"Amplitude": _POS, "Wavelength": _POS, "K": _POS}, **_X0)},
}
LABELS = [(k, e["name"]) for k, e in EQUATIONS.items()] + \
    [(k, f"{group}: {e['name']}") for group, own in LIBRARY.items() for k, e in own.items()]
for _own in LIBRARY.values():
    EQUATIONS.update(_own)
STANDARD_CURVES = [(k, EQUATIONS[k]["name"]) for k in ("line", "quadratic", "log_4p", "log_3p")]


def known(equation: dict) -> str | None:
    """The key of an equation that is one of ours (the same definition; of two such, the one of its name)."""
    definition = "".join(str((equation or {}).get("definition", "")).split())
    same = [k for k, e in EQUATIONS.items() if "".join(e["definition"].split()) == definition]
    return next((k for k in same if EQUATIONS[k]["name"] == equation.get("name")), same[0] if same else None)


def reported(equation: dict) -> list[str]:
    """The values a fit reports: its parameters, then the ones computed from them."""
    return [*(equation.get("parameters") or []), *(t["name"] for t in equation.get("transforms") or [])]


def model(key: str | dict, sets: list[int]) -> dict:
    """The model block of a fit's parameters: the equation (one of ours, or a file's own as it
    stands), its default constraints and automatic initial values for each data set."""
    eq = copy.deepcopy(EQUATIONS[key] if isinstance(key, str) else key)
    return {"equation": eq, "constraints": copy.deepcopy(eq.get("defaultConstraints") or {}),
            "initialValues": {p: [{"dataSet": {"col": {"idx": int(i)}}, "isAuto": True, "value": 0.0} for i in sets]
                              for p in eq.get("parameters") or []}}
