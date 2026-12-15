"""Prototype: explainable cold-start workout recommender (artefact of the thesis).

Implements the guidelines of Chapter 4:
  * a short onboarding form (age, gender, height, weight, weight goal, weight-loss attempt, daily activity,
    activity compared with peers) - guideline G4;
  * logistic regression, the model with the best ranking and probability quality - guideline G5;
  * a ranked top-3 shortlist instead of a single answer - guideline G7;
  * exact additive (linear SHAP) explanations translated into plain language, showing only features whose
    importance was stable in the reliability checks - guideline G6;
  * health information used as explicit, configurable safety rules rather than as a predictor - guideline G4;
  * a statement that the suggestions reflect what similar people do, not an optimal prescription.

Usage:
    rec = WorkoutRecommender().fit(training_dataframe)
    rec.recommend({'Age': 24, 'Gender': 'Male', 'Height_cm': 180, 'Weight_kg': 78, 'Weight_goal': 'Maintain',
                   'Tried_lose_weight': 0, 'Daily_activity': 2, 'Activity_vs_peers': 'More'},
                  health={'Walking_difficulty': 0})
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ['Age', 'Height_cm', 'Weight_kg', 'BMI', 'Daily_activity']
CAT = ['Gender', 'Weight_goal', 'Activity_vs_peers']
BIN = ['Tried_lose_weight']
FEATURES = NUM + CAT + BIN

# plain-language names; features with unstable importance (individual health items) are never shown
LABEL = {'Age': 'your age', 'Gender': 'your gender', 'Height_cm': 'your height', 'Weight_kg': 'your weight',
         'BMI': 'your body mass index', 'Daily_activity': 'your everyday activity level',
         'Weight_goal': 'your weight goal', 'Activity_vs_peers': 'how active you are compared with others',
         'Tried_lose_weight': 'your recent attempt to lose weight'}

# Illustrative safety rules (to be reviewed by a qualified professional before real use).
# Each rule: health flag -> (workouts moved to the end of the list, message shown to the user)
HIGH_IMPACT = ['Running & jogging', 'Team sports', 'Racquet & combat']
SAFETY_RULES = {
    'Walking_difficulty': (HIGH_IMPACT, 'Because you reported difficulty walking, high-impact activities are not suggested.'),
    'Arthritis': (HIGH_IMPACT, 'Because you reported arthritis, high-impact activities are not suggested.'),
    'Heart_condition': ([], 'Please consult a physician before starting moderate or vigorous exercise.'),
    'Stroke': ([], 'Please consult a physician before starting moderate or vigorous exercise.'),
    'Diabetes': ([], 'Please consult a physician before starting moderate or vigorous exercise.'),
}
DISCLAIMER = ('These suggestions show what people with a similar profile most often do. '
              'They are not a medical or training prescription.')


class WorkoutRecommender:
    def __init__(self, C=10.0, k=3):
        self.C, self.k = C, k

    def fit(self, df: pd.DataFrame, target: str = 'Workout'):
        num = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())])
        cat = Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                        ('enc', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
        pre = ColumnTransformer([('num', num, NUM), ('cat', cat, CAT),
                                 ('bin', SimpleImputer(strategy='most_frequent'), BIN)])
        self.model = Pipeline([('pre', pre), ('clf', LogisticRegression(C=self.C, max_iter=2000))])
        self.model.fit(df[FEATURES], df[target])
        self.classes_ = list(self.model.classes_)
        Z = self.model.named_steps['pre'].transform(df[FEATURES])
        self.background_mean_ = Z.mean(0)                       # reference point of the explanations
        names = self.model.named_steps['pre'].get_feature_names_out()
        self.column_feature_ = [next(f for f in FEATURES if n.split('__', 1)[1] == f or
                                     n.split('__', 1)[1].startswith(f + '_')) for n in names]
        return self

    def _prepare(self, profiles):
        X = pd.DataFrame(profiles if isinstance(profiles, list) else [profiles])
        if 'BMI' not in X or X['BMI'].isna().any():
            X['BMI'] = X['Weight_kg'] / (X['Height_cm'] / 100) ** 2
        return X.reindex(columns=FEATURES)

    def explain(self, X, workout):
        """Exact linear SHAP values on the log-odds scale, summed per original feature."""
        Z = self.model.named_steps['pre'].transform(X)
        coef = self.model.named_steps['clf'].coef_[self.classes_.index(workout)]
        contrib = (Z - self.background_mean_) * coef
        out = pd.DataFrame(contrib, columns=self.column_feature_).T.groupby(level=0).sum().T
        return out[FEATURES]

    @staticmethod
    def _describe(f, v):
        if f == 'Tried_lose_weight': return 'your recent attempt to lose weight' if v == 1 else 'no recent attempt to lose weight'
        if f == 'Gender': return f'your gender ({str(v).lower()})'
        if f == 'Weight_goal': return f'your goal to {str(v).lower()} weight'
        if f == 'Activity_vs_peers': return {'More': 'being more active than others', 'Less': 'being less active than others',
                                             'Same': 'being as active as others'}.get(v, LABEL[f])
        if f == 'Daily_activity': return 'your everyday activity level'
        if f == 'BMI': return f'your body mass index ({v:.0f})'
        units = {'Age': '', 'Height_cm': ' cm', 'Weight_kg': ' kg'}
        return f'{LABEL[f]} ({v:.0f}{units[f]})'

    def recommend(self, profile: dict, health: dict | None = None):
        X = self._prepare(profile)
        proba = self.model.predict_proba(X)[0]
        order = [self.classes_[i] for i in np.argsort(-proba)]
        health = health or {}
        moved, notes = set(), []
        for flag, (avoid, msg) in SAFETY_RULES.items():
            if health.get(flag) == 1:
                moved |= set(avoid)
                if msg not in notes: notes.append(msg)
        order = [w for w in order if w not in moved] + [w for w in order if w in moved]
        items = []
        for w in order[:self.k]:
            sv = self.explain(X, w).iloc[0].sort_values(ascending=False)
            reasons = [self._describe(f, X.iloc[0][f]) for f, v in sv.items() if v > 0.05][:2]
            items.append({'workout': w, 'probability': float(proba[self.classes_.index(w)]),
                          'reasons': reasons,
                          'text': f'{w}: suggested mainly because of ' + ' and '.join(reasons) + '.'
                          if reasons else f'{w}: a common choice for people like you.'})
        return {'recommendations': items, 'safety_notes': notes, 'disclaimer': DISCLAIMER}

    def rank_matrix(self, X: pd.DataFrame, health: pd.DataFrame | None = None):
        """Probability matrix for batch evaluation; safety rules push excluded workouts below all others."""
        P = self.model.predict_proba(self._prepare(X.to_dict('records')))
        if health is not None:
            for flag, (avoid, _) in SAFETY_RULES.items():
                if flag in health and avoid:
                    m = (health[flag].values == 1)
                    for w in avoid: P[m, self.classes_.index(w)] -= 2.0
        return P
