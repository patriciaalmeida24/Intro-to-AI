# Belief Revision Engine
# Step 1: formula representation, parsing, CNF conversion
# Step 2: resolution-based entailment
# Step 3: partial meet contraction with priority ordering
# Step 4: expansion + revision (Levi identity)

from itertools import combinations

# ------------------------------------------------------------
# Step 1: formula representation, parsing, CNF conversion
# ------------------------------------------------------------
# ------------------------------------------------------------
# Formula classes
# ------------------------------------------------------------

class Formula:
    "Base class for all logical formulas."
    def __eq__(self, other):
        return isinstance(other, self.__class__) and self.__dict__ == other.__dict__

    def __hash__(self):
        return hash(repr(self))

class Atom(Formula):
    "A propositional variable, e.g. 'p', 'rain'."
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name

class Not(Formula):
    "Negation: ¬φ"
    def __init__(self, operand):
        self.operand = operand

    def __repr__(self):
        return "~" + str(self.operand)

class And(Formula):
    "Conjunction: φ ∧ ψ"
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def __repr__(self):
        return "(" + str(self.left) + " & " + str(self.right) + ")"

class Or(Formula):
    "Disjunction: φ ∨ ψ"
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def __repr__(self):
        return "(" + str(self.left) + " | " + str(self.right) + ")"

class Implies(Formula):
    "Implication: φ → ψ"
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def __repr__(self):
        return "(" + str(self.left) + " >> " + str(self.right) + ")"

class Biconditional(Formula):
    "Biconditional: φ ↔ ψ"
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def __repr__(self):
        return "(" + str(self.left) + " <-> " + str(self.right) + ")"


# ------------------------------------------------------------
# Parser (recursive descent)
# ------------------------------------------------------------
# Grammar (lowest precedence first):
#   formula       := biconditional
#   biconditional := implication (<-> implication)
#   implication   := disjunction (>> disjunction)
#   disjunction   := conjunction (| conjunction)
#   conjunction   := negation (& negation)
#   negation      := ~ negation | atom
#   atom          := IDENTIFIER | ( formula )

class Parser:
    "Recursive descent parser for propositional logic formulas."

    def __init__(self, text):
        self.tokens = self._tokenize(text)
        self.pos = 0

    def _tokenize(self, text):
        tokens = []
        i = 0
        while i < len(text):
            c = text[i]
            if c.isspace():
                i += 1
                continue
            # multi-char operators first, otherwise '<->' would be read as '<' then '-' then '>'
            if text[i:i+3] == "<->":
                tokens.append("<->")
                i += 3
            elif text[i:i+2] == ">>":
                tokens.append(">>")
                i += 2
            elif c in ("~", "&", "|", "(", ")"):
                tokens.append(c)
                i += 1
            elif c.isalnum() or c == "_":
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == "_"):
                    j += 1
                tokens.append(text[i:j])
                i = j
            else:
                raise ValueError("Unknown character: '" + c + "'")
        return tokens

    def _peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _consume(self, expected=None):
        token = self.tokens[self.pos]
        if expected is not None and token != expected:
            raise ValueError("Expected '" + expected + "', got '" + token + "'")
        self.pos += 1
        return token

    def parse(self):
        result = self._parse_biconditional()
        if self.pos != len(self.tokens):
            raise ValueError("Unexpected token: '" + str(self._peek()) + "'")
        return result

    def _parse_biconditional(self):
        left = self._parse_implication()
        while self._peek() == "<->":
            self._consume("<->")
            right = self._parse_implication()
            left = Biconditional(left, right)
        return left

    def _parse_implication(self):
        left = self._parse_disjunction()
        while self._peek() == ">>":
            self._consume(">>")
            right = self._parse_disjunction()
            left = Implies(left, right)
        return left

    def _parse_disjunction(self):
        left = self._parse_conjunction()
        while self._peek() == "|":
            self._consume("|")
            right = self._parse_conjunction()
            left = Or(left, right)
        return left

    def _parse_conjunction(self):
        left = self._parse_negation()
        while self._peek() == "&":
            self._consume("&")
            right = self._parse_negation()
            left = And(left, right)
        return left

    def _parse_negation(self):
        if self._peek() == "~":
            self._consume("~")
            return Not(self._parse_negation())
        return self._parse_atom()

    def _parse_atom(self):
        token = self._peek()
        if token == "(":
            self._consume("(")
            formula = self._parse_biconditional()
            self._consume(")")
            return formula
        if token is None or token in ("&", "|", ">>", "<->", ")"):
            raise ValueError("Expected atom, got '" + str(token) + "'")
        self._consume()
        return Atom(token)

def parse(text):
    "Parse a formula string into a Formula object."
    return Parser(text).parse()

# ------------------------------------------------------------
# CNF conversion
# ------------------------------------------------------------

def eliminate_biconditional(formula):
    if isinstance(formula, Atom):
        return formula
    if isinstance(formula, Not):
        return Not(eliminate_biconditional(formula.operand))
    if isinstance(formula, And):
        return And(eliminate_biconditional(formula.left),
                   eliminate_biconditional(formula.right))
    if isinstance(formula, Or):
        return Or(eliminate_biconditional(formula.left),
                  eliminate_biconditional(formula.right))
    if isinstance(formula, Implies):
        return Implies(eliminate_biconditional(formula.left),
                       eliminate_biconditional(formula.right))
    if isinstance(formula, Biconditional):
        # (a <-> b) becomes (a -> b) & (b -> a)
        left = eliminate_biconditional(formula.left)
        right = eliminate_biconditional(formula.right)
        return And(Implies(left, right), Implies(right, left))
    raise TypeError("Unknown formula type: " + str(type(formula)))

def eliminate_implication(formula):
    if isinstance(formula, Atom):
        return formula
    if isinstance(formula, Not):
        return Not(eliminate_implication(formula.operand))
    if isinstance(formula, And):
        return And(eliminate_implication(formula.left),
                   eliminate_implication(formula.right))
    if isinstance(formula, Or):
        return Or(eliminate_implication(formula.left),
                  eliminate_implication(formula.right))
    if isinstance(formula, Implies):
        # (a -> b) becomes (~a | b)
        left = eliminate_implication(formula.left)
        right = eliminate_implication(formula.right)
        return Or(Not(left), right)
    raise TypeError("Unknown formula type: " + str(type(formula)))

def push_negation_inward(formula):
    if isinstance(formula, Atom):
        return formula
    if isinstance(formula, Not):
        inner = formula.operand
        # double negation
        if isinstance(inner, Not):
            return push_negation_inward(inner.operand)
        # De Morgan: ~(a & b) = ~a | ~b
        if isinstance(inner, And):
            return Or(push_negation_inward(Not(inner.left)),
                      push_negation_inward(Not(inner.right)))
        # De Morgan: ~(a | b) = ~a & ~b
        if isinstance(inner, Or):
            return And(push_negation_inward(Not(inner.left)),
                       push_negation_inward(Not(inner.right)))
        if isinstance(inner, Atom):
            return formula
    if isinstance(formula, And):
        return And(push_negation_inward(formula.left),
                   push_negation_inward(formula.right))
    if isinstance(formula, Or):
        return Or(push_negation_inward(formula.left),
                  push_negation_inward(formula.right))
    raise TypeError("Unknown formula type: " + str(type(formula)))

def distribute_or_over_and(formula):
    if isinstance(formula, (Atom, Not)):
        return formula
    if isinstance(formula, And):
        return And(distribute_or_over_and(formula.left),
                   distribute_or_over_and(formula.right))
    if isinstance(formula, Or):
        left = distribute_or_over_and(formula.left)
        right = distribute_or_over_and(formula.right)
        # (a & b) | c  =>  (a | c) & (b | c)
        if isinstance(left, And):
            return distribute_or_over_and(
                And(Or(left.left, right), Or(left.right, right))
            )
        # a | (b & c)  =>  (a | b) & (a | c)
        if isinstance(right, And):
            return distribute_or_over_and(
                And(Or(left, right.left), Or(left, right.right))
            )
        return Or(left, right)
    raise TypeError("Unknown formula type: " + str(type(formula)))

def to_cnf(formula):
    "Convert a Formula to CNF."
    formula = eliminate_biconditional(formula)
    formula = eliminate_implication(formula)
    formula = push_negation_inward(formula)
    formula = distribute_or_over_and(formula)
    return formula


# ------------------------------------------------------------
# Clause extraction
# ------------------------------------------------------------
# Literals are represented as strings: "p" or "~p". Clauses are
# frozensets of literals.

def _literal_to_str(formula):
    if isinstance(formula, Atom):
        return formula.name
    if isinstance(formula, Not) and isinstance(formula.operand, Atom):
        return "~" + formula.operand.name
    raise ValueError("Not a literal: " + str(formula))

def _negate_literal(lit):
    if lit.startswith("~"):
        return lit[1:]
    return "~" + lit

def _split_on(op_class, formula):
    # Flatten a left-leaning binary tree of And/Or into a list
    if isinstance(formula, op_class):
        return _split_on(op_class, formula.left) + _split_on(op_class, formula.right)
    return [formula]


def extract_clauses(cnf_formula):
    "Extract clause set from a formula already in CNF."
    clauses = set()
    for conjunct in _split_on(And, cnf_formula):
        literals = set()
        is_tautology = False
        for disj in _split_on(Or, conjunct):
            lit = _literal_to_str(disj)
            # if a clause contains both p and ~p it's a tautology, drop it
            if _negate_literal(lit) in literals:
                is_tautology = True
                break
            literals.add(lit)
        if not is_tautology:
            clauses.add(frozenset(literals))
    return clauses


def to_clauses(formula):
    "Convert any formula to its clause set."
    return extract_clauses(to_cnf(formula))


# ------------------------------------------------------------
# Step 2: resolution-based entailment
# ------------------------------------------------------------
# ------------------------------------------------------------
# Resolution
# ------------------------------------------------------------

def resolve(c1, c2):
    "Return all non-tautological resolvents of c1 and c2"
    resolvents = set()
    for lit in c1:
        neg = _negate_literal(lit)
        if neg in c2:
            new_clause = (c1 - {lit}) | (c2 - {neg})
            # discard tautological resolvents (clauses containing l and ~l)
            tautology = False
            for l in new_clause:
                if _negate_literal(l) in new_clause:
                    tautology = True
                    break
            if not tautology:
                resolvents.add(frozenset(new_clause))
    return resolvents


def pl_resolution(clauses):
    "Return True iff the clause set is unsatisfiable."
    clauses = set(clauses)
    # the empty clause itself is unsatisfiable
    if frozenset() in clauses:
        return True

    while True:
        clause_list = list(clauses)
        new = set()
        # try resolving every pair of clauses
        for i in range(len(clause_list)):
            for j in range(i + 1, len(clause_list)):
                resolvents = resolve(clause_list[i], clause_list[j])
                # empty clause -> contradiction derived
                if frozenset() in resolvents:
                    return True
                new |= resolvents
        # no new information generated -> we've reached a fixed point
        if new.issubset(clauses):
            return False
        clauses |= new


def entails(kb_formulas, query):
    "Return True iff KB entails query.  KB ⊨ φ  iff  KB ∪ {¬φ}  is unsatisfiable."
    if isinstance(query, str):
        query = parse(query)

    parsed_kb = []
    for f in kb_formulas:
        if isinstance(f, str):
            parsed_kb.append(parse(f))
        else:
            parsed_kb.append(f)

    clause_set = set()
    for f in parsed_kb:
        clause_set |= to_clauses(f)
    clause_set |= to_clauses(Not(query))

    return pl_resolution(clause_set)


# ------------------------------------------------------------
# Belief & belief base
# ------------------------------------------------------------

class Belief:
    "A propositional formula with an integer priority."
    # Equality ignores priority on purpose so that re-adding a belief
    # with a different priority still counts as a duplicate.
    def __init__(self, formula, priority=1):
        if isinstance(formula, str):
            self.formula = parse(formula)
        else:
            self.formula = formula
        self.priority = priority

    def __repr__(self):
        return '"' + str(self.formula) + '" (priority=' + str(self.priority) + ')'

    def __eq__(self, other):
        return isinstance(other, Belief) and self.formula == other.formula

    def __hash__(self):
        return hash(self.formula)


class BeliefBase:
    "The agent's belief base."
    def __init__(self):
        self.beliefs = []

    def add(self, formula, priority=1):
        belief = Belief(formula, priority)
        if belief in self.beliefs:
            print("Duplicate (skipped): " + str(belief))
            return
        self.beliefs.append(belief)
        print("Added: " + str(belief))

    def remove(self, formula):
        target = Belief(formula)
        before = len(self.beliefs)
        kept = []
        for b in self.beliefs:
            if b != target:
                kept.append(b)
        self.beliefs = kept
        if len(self.beliefs) < before:
            print('Removed: "' + str(target.formula) + '"')
        else:
            print('Not found: "' + str(target.formula) + '"')

    def show(self):
        if not self.beliefs:
            print("Belief base is empty.")
            return
        print("Current beliefs:")
        ordered = sorted(self.beliefs, key=lambda x: x.priority, reverse=True)
        for b in ordered:
            print("  " + str(b))

    def clauses(self):
        cs = set()
        for b in self.beliefs:
            cs |= to_clauses(b.formula)
        return cs

    def entails(self, query):
        return entails([b.formula for b in self.beliefs], query)

    def is_consistent(self):
        return not pl_resolution(self.clauses())

    def copy(self):
        new_bb = BeliefBase()
        new_bb.beliefs = list(self.beliefs)
        return new_bb


# ------------------------------------------------------------
# Step 3: contraction via partial meet contraction
# ------------------------------------------------------------

def _remainder_sets(beliefs, formula):
    "Compute B ⊥ φ: all maximal subsets of 'beliefs' that do not entail 'formula'."
    if isinstance(formula, str):
        formula = parse(formula)

    n = len(beliefs)
    remainders = []

    # try every subset, smallest first (size doesn't really matter here,
    # we filter by maximality anyway)
    for size in range(n + 1):
        for indices in combinations(range(n), size):
            subset = [beliefs[i] for i in indices]
            formulas = [b.formula for b in subset]

            # condition 1
            if entails(formulas, formula):
                continue

            # condition 2: maximality check
            outside = []
            for i in range(n):
                if i not in indices:
                    outside.append(beliefs[i])

            is_maximal = True
            for b in outside:
                if not entails(formulas + [b.formula], formula):
                    is_maximal = False
                    break

            if is_maximal:
                remainders.append(subset)

    return remainders


def _selection_function(remainders):
    "Priority-based selection γ."
    
    # Score each remainder by the sum of its beliefs' priorities and
    # keep all remainders that achieve the maximum (ties broken by
    # taking the intersection of all tied remainders in contract()).
    if not remainders:
        return []

    scores = []
    for r in remainders:
        s = 0
        for b in r:
            s += b.priority
        scores.append(s)

    best = max(scores)
    selected = []
    for r, s in zip(remainders, scores):
        if s == best:
            selected.append(r)
    return selected


def contract(belief_base, formula):
    "Partial meet contraction: B ÷ φ. Returns a new BeliefBase, while original is not mutated."
    if isinstance(formula, str):
        formula = parse(formula)

    # Vacuity postulate: if KB doesn't entail φ, nothing to do
    if not belief_base.entails(formula):
        print('Vacuous contraction: KB does not entail "' + str(formula) + '", unchanged.')
        return belief_base.copy()

    # Tautology special case: no subset (not even empty) can avoid entailing a tautology,
    # so the only consistent answer is the empty belief base.
    if entails([], formula):
        print('"' + str(formula) + '" is a tautology, so the result is empty belief base.')
        return BeliefBase()

    remainders = _remainder_sets(belief_base.beliefs, formula)

    # shouldn't normally happen after the tautology guard above, but just in case
    if not remainders:
        return BeliefBase()

    selected = _selection_function(remainders)

    # Intersection: keep only beliefs that appear in every selected remainder.
    # This is what makes it "partial meet" rather than maxichoice.
    intersection = []
    for b in selected[0]:
        in_all = True
        for r in selected:
            if b not in r:
                in_all = False
                break
        if in_all:
            intersection.append(b)

    new_bb = BeliefBase()
    new_bb.beliefs = intersection
    print('Contracted "' + str(formula) + '". Beliefs retained: ' + str(len(intersection)))
    return new_bb


# ------------------------------------------------------------
# Step 4: expansion & revision
# ------------------------------------------------------------

def expand(belief_base, formula, priority=1):
    "Expansion B + φ. Just adds φ, but doesn't check for consistency."
    new_bb = belief_base.copy()
    new_bb.add(formula, priority)
    if isinstance(formula, str):
        printed = parse(formula)
    else:
        printed = formula
    print('Expanded with "' + str(printed) + '".')
    return new_bb


def revise(belief_base, formula, priority=1):
    "Revision via the Levi identity:  B * φ = (B ÷ ¬φ) + φ."
    if isinstance(formula, str):
        formula = parse(formula)

    print('\n--- Revising with "' + str(formula) + '" ---')

    # step 1: contract the negation
    negation = Not(formula)
    contracted = contract(belief_base, negation)

    # step 2: expand with φ
    revised = expand(contracted, formula, priority)

    return revised


# ------------------------------------------------------------
# Demo / tests
# ------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("Step 1 & 2: Belief Base + Entailment")
    print("=" * 55)
    bb = BeliefBase()
    bb.add("rain", priority=2)
    bb.add("rain >> wet", priority=1)
    bb.add("wet", priority=1)
    bb.add("rain", priority=2)  # duplicate, should be skipped
    bb.show()

    print("\n--- Entailment tests ---")
    tests = [
        ("wet",        True),
        ("rain",       True),
        ("rain & wet", True),
        ("~rain",      False),
        ("snow",       False),
        ("wet | snow", True),
    ]
    for query, expected in tests:
        got = bb.entails(query)
        if got == expected:
            mark = "OK  "
        else:
            mark = "FAIL"
        print("[" + mark + "] KB |= " + query.ljust(15) + " -> " + str(got))

    print("\n  KB consistent? " + str(bb.is_consistent()))

    # ----------------------------------------------------------
    print("\n" + "=" * 55)
    print("Step 3: Contraction")
    print("=" * 55)

    # Test 1: basic contraction
    print("\n--- Test 1: Contract 'wet' from {rain, rain>>wet, wet} ---")
    bb1 = BeliefBase()
    bb1.add("rain",       priority=3)
    bb1.add("rain >> wet", priority=2)
    bb1.add("wet",        priority=1)
    print("Before:")
    bb1.show()
    result1 = contract(bb1, "wet")
    print("After:")
    result1.show()
    print("Result entails 'wet'? " + str(result1.entails('wet')) + " (expected False)")

    # Test 2: vacuity postulate
    print("\n--- Test 2: Vacuous contraction (KB doesn't entail 'snow') ---")
    bb2 = BeliefBase()
    bb2.add("rain", priority=2)
    bb2.add("wet",  priority=1)
    result2 = contract(bb2, "snow")
    print("After (should be unchanged):")
    result2.show()

    # Test 3: priority decides which belief gets dropped.
    # Both 'p' alone and 'p>>q' alone, when combined, entail 'q'.
    # To contract 'q' we must drop one of them; the lower-priority one should go.
    print("\n--- Test 3: Priority ordering ---")
    bb3 = BeliefBase()
    bb3.add("p",      priority=3)   # high priority -> kept
    bb3.add("p >> q", priority=1)   # low priority  -> dropped
    print("Before:")
    bb3.show()
    result3 = contract(bb3, "q")
    print("After contracting 'q':")
    result3.show()
    p_kept = False
    pq_kept = False
    for b in result3.beliefs:
        if str(b.formula) == "p":
            p_kept = True
        if "p >> q" in str(b.formula):
            pq_kept = True
    print("  'p' retained?     " + str(p_kept))
    print("  'p>>q' retained?  " + str(pq_kept))

    # Test 4: contracting a tautology -> empty belief base
    print("\n--- Test 4: Contracting a tautology ---")
    bb4 = BeliefBase()
    bb4.add("p", priority=1)
    result4 = contract(bb4, "p | ~p")
    print("After contracting tautology 'p | ~p':")
    result4.show()

    # ----------------------------------------------------------
    print("\n" + "=" * 55)
    print("Step 4: Expansion & Revision")
    print("=" * 55)

    # Test 1: basic expansion
    print("\n--- Test 1: Expansion (no conflict) ---")
    bb_exp = BeliefBase()
    bb_exp.add("rain",        priority=2)
    bb_exp.add("rain >> wet", priority=1)
    print("Before:")
    bb_exp.show()
    result_exp = expand(bb_exp, "cold", priority=2)
    print("After expanding with 'cold':")
    result_exp.show()
    print("Entails 'cold'?  " + str(result_exp.entails('cold')) + " (expected True)")
    print("Still consistent? " + str(result_exp.is_consistent()))

    # Test 2: expansion can introduce inconsistency (no consistency check on +)
    print("\n--- Test 2: Expansion causing inconsistency ---")
    bb_inc = BeliefBase()
    bb_inc.add("rain",  priority=2)
    bb_inc.add("~rain", priority=1)
    print("Belief base with {rain, ~rain}:")
    bb_inc.show()
    print("Consistent? " + str(bb_inc.is_consistent()) + " (expected False)")

    # Test 3: revision should resolve a contradiction.
    # KB believes 'dry'; we receive '~dry'. Revision should drop 'dry' and add '~dry'.
    print("\n--- Test 3: Revision resolves contradiction ---")
    bb_rev1 = BeliefBase()
    bb_rev1.add("dry",       priority=2)
    bb_rev1.add("sunny",     priority=3)
    print("Before:")
    bb_rev1.show()
    result_rev1 = revise(bb_rev1, "~dry", priority=2)
    print("After revising with '~dry':")
    result_rev1.show()
    print("Entails '~dry'?  " + str(result_rev1.entails('~dry')) + " (expected True)")
    print("Entails 'dry'?   " + str(result_rev1.entails('dry'))  + " (expected False)")
    print("Consistent?      " + str(result_rev1.is_consistent()) + " (expected True)")

    # Test 4: revising with a non-contradicting formula should equal expansion
    # (this is a consequence of the vacuity of the contraction step)
    print("\n--- Test 4: Revision with non-contradicting formula ---")
    bb_rev2 = BeliefBase()
    bb_rev2.add("rain",        priority=2)
    bb_rev2.add("rain >> wet", priority=1)
    print("Before:")
    bb_rev2.show()
    result_rev2 = revise(bb_rev2, "cold", priority=1)
    print("After revising with 'cold' (no conflict):")
    result_rev2.show()
    print("Entails 'cold'? " + str(result_rev2.entails('cold')) + " (expected True)")
    print("Consistent?     " + str(result_rev2.is_consistent()))

    # ----------------------------------------------------------
    # AGM postulate checks
    # ----------------------------------------------------------
    print("\n" + "=" * 55)
    print("AGM POSTULATE VERIFICATION")
    print("=" * 55)

    bb_agm = BeliefBase()
    bb_agm.add("p",      priority=2)
    bb_agm.add("p >> q", priority=1)

    phi = "~p"
    revised_agm = revise(bb_agm, phi, priority=2)

    print("\nOriginal KB: {p, p>>q}")
    print("Revising with: " + phi)
    print("Result:")
    revised_agm.show()

    # Success: revised KB entails phi
    success = revised_agm.entails(phi)
    if success:
        tag = "OK"
    else:
        tag = "FAIL"
    print("\n  [" + tag + "] Success: KB*phi |= phi -> " + str(success))

    # Consistency: revised KB is consistent (phi = ~p is not a contradiction)
    consistent = revised_agm.is_consistent()
    if consistent:
        tag = "OK"
    else:
        tag = "FAIL"
    print("[" + tag + "] Consistency: KB*phi is consistent -> " + str(consistent))

    # Inclusion: every belief in KB*phi is in KB+phi
    expanded_agm = expand(bb_agm, phi, priority=2)
    kb_star_formulas = set()
    for b in revised_agm.beliefs:
        kb_star_formulas.add(repr(b.formula))
    kb_plus_formulas = set()
    for b in expanded_agm.beliefs:
        kb_plus_formulas.add(repr(b.formula))
    inclusion = kb_star_formulas.issubset(kb_plus_formulas)
    if inclusion:
        tag = "OK"
    else:
        tag = "FAIL"
    print("[" + tag + "] Inclusion: KB*phi subset of KB+phi -> " + str(inclusion))

    # Vacuity: if KB does not entail ~phi, then KB*phi = KB+phi
    phi2 = "r"  # unrelated atom, KB doesn't entail ~r
    revised_vac = revise(bb_agm, phi2, priority=1)
    expanded_vac = expand(bb_agm, phi2, priority=1)
    vac_star = set()
    for b in revised_vac.beliefs:
        vac_star.add(repr(b.formula))
    vac_plus = set()
    for b in expanded_vac.beliefs:
        vac_plus.add(repr(b.formula))
    vacuity = vac_star == vac_plus
    if vacuity:
        tag = "OK"
    else:
        tag = "FAIL"
    print("[" + tag + "] Vacuity: KB*phi = KB+phi (no conflict) -> " + str(vacuity))

    # Extensionality: logically equivalent inputs -> same result.
    # 'p | ~p' and 'q | ~q' are both tautologies, so revising by either
    # is a vacuous contraction (KB never entails a contradiction).
    # The two results contain syntactically different formulas, so we
    # compare them by logical equivalence (mutual entailment), not by text.
    rev_taut1 = revise(bb_agm, "p | ~p", priority=1)
    rev_taut2 = revise(bb_agm, "q | ~q", priority=1)
    extensionality = True
    for b in rev_taut1.beliefs:
        if not rev_taut2.entails(b.formula):
            extensionality = False
    for b in rev_taut2.beliefs:
        if not rev_taut1.entails(b.formula):
            extensionality = False
    if extensionality:
        tag = "OK"
    else:
        tag = "FAIL"
    print("[" + tag + "] Extensionality: equivalent phi,psi => KB*phi=KB*psi -> " + str(extensionality))
