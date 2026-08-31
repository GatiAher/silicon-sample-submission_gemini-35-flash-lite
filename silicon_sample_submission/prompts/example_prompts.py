import re
from typing import NamedTuple

user_prompt_pattern = {
    "black_box_functions": """Black Box Functions:\n[black_box_functions]""",
    "design_challenge": "Challenge: [design_challenge]",
    "esi": "Typical Solutions: [esi]",
    "eesi": "Typical Solutions: [eesi]",
    "solution": "Evaluate this Solution: [solution]",
}

# Creative Product Semantic Scale

_cpss_blurb = {
    "Novelty": "Novelty is the extent of newness of the product: in terms of the number and extent of new processes, new techniques, new materials, new concepts included. The newness of the product both in and out of field; the effects of the product on future creative products.",
    "Resolution": "Like the resolution of a musical chord, resolution is the degree to which the product fits or meets the needs of the problematic situation.",
    "Style": "Style is the degree to which the product combines unlike elements into a refined, developed, coherent whole statement or unit.",
}


class CPSSItem(NamedTuple):
    """One CPSS semantic-differential word pair.

    `polarity` controls presentation order only, not which word is the
    low/high pole: `word_low` is always the low-creativity word and
    `word_high` is always the high-creativity word. When filling the
    prompt, "F" items present Word_1=word_low, Word_2=word_high; "R" items
    flip that to Word_1=word_high, Word_2=word_low. See
    `cpss_prompt_variables` and `score_cpss_response`.
    """

    polarity: str  # "F" or "R"
    word_low: str
    word_high: str


_cpss = {
    "Novelty": {
        "Original": [
            CPSSItem("F", "Over Used", "Fresh"),
            CPSSItem("F", "Predictable", "Novel"),
            CPSSItem("F", "Usual", "Unusual"),
            CPSSItem("R", "Ordinary", "Unique"),
            CPSSItem("R", "Conventional", "Original"),
        ],
        "Surprising": [
            CPSSItem("F", "Stale", "Startling"),
            CPSSItem("F", "Customary", "Surprising"),
            CPSSItem("R", "Commonplace", "Astonishing"),
            CPSSItem("R", "Old Fashioned", "Shocking"),
            CPSSItem("R", "Common", "Astounding"),
        ],
        "Germinal": [
            CPSSItem("F", "Warmed Over", "Trendsetting"),
            CPSSItem("R", "Average", "Revolutionary"),
            CPSSItem("R", "Old Hat", "Radical"),
            CPSSItem("F", "Uninfluential", "Influential"),
            CPSSItem("R", "Unprogressive", "Pioneering"),
        ],
    },
    "Resolution": {
        "Valuable": [
            CPSSItem("F", "Worthless", "Valuable"),
            CPSSItem("R", "Unimportant", "Important"),
            CPSSItem("R", "Insignificant", "Significant"),
            CPSSItem("F", "Inessential", "Essential"),
            CPSSItem("F", "Unnecessary", "Necessary"),
        ],
        "Logical": [
            CPSSItem("F", "Illogical", "Logical"),
            CPSSItem("R", "Senseless", "Makes Sense"),
            CPSSItem("F", "Irrelevant", "Relevant"),
            CPSSItem("R", "Inappropriate", "Appropriate"),
            CPSSItem("R", "Inadequate", "Adequate"),
        ],
        "Useful": [
            CPSSItem("F", "Ineffective", "Effective"),
            CPSSItem("R", "Nonfunctional", "Functional"),
            CPSSItem("R", "Inoperable", "Operable"),
            CPSSItem("F", "Useless", "Useful"),
            CPSSItem("R", "Unworkable", "Workable"),
        ],
    },
    "Style": {
        "Organic": [
            CPSSItem("F", "Disordered", "Ordered"),
            CPSSItem("R", "Disarranged", "Arranged"),
            CPSSItem("R", "Disorganized", "Organized"),
            CPSSItem("F", "Formless", "Formed"),
            CPSSItem("F", "Incomplete", "Complete"),
        ],
        "Elegant": [
            CPSSItem("R", "Awkward", "Graceful"),
            CPSSItem("F", "Repelling", "Charming"),
            CPSSItem("F", "Coarse", "Elegant"),
            CPSSItem("R", "Unattractive", "Attractive"),
            CPSSItem("R", "Busy", "Refined"),
        ],
        "Complex": [
            CPSSItem("R", "Straightforward", "Intricate"),
            CPSSItem("F", "Simple", "Complex"),
            CPSSItem("F", "Plain", "Ornate"),
            CPSSItem("R", "Uncomplicated", "Complicated"),
            CPSSItem("F", "Boring", "Interesting"),
        ],
        "Understandable": [
            CPSSItem("R", "Meaningless", "Meaningful"),
            CPSSItem("F", "Mystifying", "Understandable"),
            CPSSItem("R", "Unintelligible", "Intelligible"),
            CPSSItem("R", "Ambiguous", "Clear"),
            CPSSItem("F", "Unexplained", "Self-Explanatory"),
        ],
        "Well-Crafted": [
            CPSSItem("R", "Bungling", "Skillful"),
            CPSSItem("R", "Botched", "Well-Made"),
            CPSSItem("F", "Crude", "Well-Crafted"),
            CPSSItem("R", "Sloppy", "Meticulous"),
            CPSSItem("F", "Careless", "Careful"),
        ],
    },
}


def iter_cpss_items():
    """Yield (dimension, subscale, item_index, CPSSItem) for every CPSS item."""
    for dimension, subscales in _cpss.items():
        for subscale, items in subscales.items():
            for item_index, item in enumerate(items):
                yield dimension, subscale, item_index, item


def cpss_item_key(dimension: str, subscale: str, item_index: int) -> str:
    """Readable id for an item, e.g. 'N-O-0' - handy as a dict/DataFrame key."""
    return f"{dimension[0]}-{subscale[0]}-{item_index}"


def cpss_prompt_variables(dimension: str, subscale: str, item_index: int) -> dict:
    """Look up the [blurb_key]/[blurb_value]/[Word_1]/[Word_2] substitutions
    for the `cpss` prompt template, applying the F/R presentation flip."""
    item = _cpss[dimension][subscale][item_index]
    if item.polarity == "F":
        word_1, word_2 = item.word_low, item.word_high
    else:
        word_1, word_2 = item.word_high, item.word_low
    return {
        "blurb_key": dimension,
        "blurb_value": _cpss_blurb[dimension],
        "Word_1": word_1,
        "Word_2": word_2,
    }


def fill_cpss_prompt(dimension: str, subscale: str, item_index: int) -> str:
    """Return the `cpss` system prompt with placeholders filled in
    for the given item."""
    text = prompts["cpss"]["system_prompt_text"]
    for key, value in cpss_prompt_variables(dimension, subscale, item_index).items():
        text = text.replace(f"[{key}]", value)
    return text


_LEADING_LIKERT_RE = re.compile(r"\s*([1-7])\b")


def score_cpss_response(dimension: str, subscale: str, item_index: int, response_text: str) -> int:
    """Parse a model response like '5. Somewhat Unique' into a canonical
    1 (low) - 7 (high) creativity score, correcting for the item's F/R
    presentation flip so scores are comparable/correlatable across items."""
    match = _LEADING_LIKERT_RE.match(response_text)
    if not match:
        raise ValueError(f"Could not parse a 1-7 Likert score from: {response_text!r}")
    raw_score = int(match.group(1))
    item = _cpss[dimension][subscale][item_index]
    return raw_score if item.polarity == "F" else 8 - raw_score


prompts = {
    # PROMPT Elaborate on Episodic Stimulus Intervention
    # Goal: Use episodic stimulus intervention as a basis to create a typical reference problem set
    "eesi": {
        "system_prompt_text": """# Identity

# Instructions

* Write one paragraph describing each distinct solution or practice: how it is set-up and how it works.
* If a solution is repeated, only describe it once in the output. 
* Summarize each idea with a set of 3 verbs and a set of 3 nouns.

# Examples

<user_query>Challenge: Separate egg whites from egg yolks.

Typical Solutions:
Grandma May cracks an egg directly into her clean, cupped hand over a bowl, allowing the egg white to slip through her slightly parted fingers while the yolk remains intact in her palm.
Alternatively, you can squeeze an empty plastic water bottle slightly, place its opening against a yolk in a bowl, and release your grip to instantly suck the unbroken yolk into the bottle.
Lisa uses the plastic water bottle trick to suck up egg yolks.
</user_query>

<assistant_response>
1. Crack an egg directly into your clean, cupped hand over a bowl, allowing the egg white to slip through your slightly parted fingers while the yolk remains intact in your palm.

**Verbs:** Crack, Hold, Slip
**Nouns:** Bowl, Hand, Fingers

2. Squeeze an empty plastic water bottle slightly. Place its opening against a yolk in a bowl and release your grip to instantly suck the unbroken yolk into the bottle.

**Verbs:** Squeeze, Suck, Grip
**Nouns:** Bottle, Bowl, Hand
</assistant_response>
""",
        "user_prompt_construct": [
            ["design_challenge", "esi"],
        ],
    },
    # PROMPT Black Box Functions
    # Goal: Use functional basis to describe core functions (black box requirements, power sources, inputs, outputs, signals)
    "bbf": {
        "system_prompt_text": """# Identity

In science, computing, and engineering, a black box is a system which can be viewed in terms of its inputs and outputs (or transfer characteristics), without any knowledge of its internal workings. Inputs and outputs can be material flows, energy flows, or signals (attached to material or energy flows).

Your task is to decide what counts as input and output, and list the bare minimum black box functions a solution must fulfill to satisfy the provided design challenge.

# Instructions

* Rewrite the design challenge as a set of *bare minimum* black box inputs and outputs.
* Any solution (e.g., procedure, device, or system) that satisfies the design challenge must satisfy ALL the black box inputs and outputs.
* The black box functions should be solution-agnostic. It should not depend on the solution using specific components in specific ways.
* Use the list of provided typical solutions to check your black box inputs and outputs.
* Bold the functional basis verbs (surround with double asterisk).
* Put the functional basis nouns in italics and parentheses at the end of the input / output.

## Functional Basis Verbs

1. **Branch** — To cause a flow (material, energy, signal) to no longer be joined or mixed. A.k.a., the solution separates, divides, extracts, removes, or distributes flows.
2. **Channel** — To cause a flow (material, energy, signal) to move from one location to another location. A.k.a., the solution imports, exports, transfers, transports, transmits, guides, translates, rotates, or allows degree of freedom to flows.
3. **Connect** — To bring two or more flows (material, energy, signal) together. A.k.a., the solution couples, joins, links, or mixes flows.
4. **Control magnitude** — To alter or govern the size or amplitude of a flow (material, energy, signal). A.k.a., the solution actuates, regulates, increases, decreases, changes, increments, decrements, shapes, conditions, stops, prevents, or inhibits flows.
5. **Convert** — To change from one form of a flow (material, energy, signal) to another. For completeness, any type of flow conversion is valid. In practice, conversions such as convert electricity to torque will be more common than convert solid to optical energy.
6. **Provision** — To accumulate or provide a material or energy flow. A.k.a., the solution stores, contains, collects, or supplies flows.
7. **Signal** — To provide information on a material, energy or signal flow as an output signal flow. The information providing flow passes through the function unchanged. A.k.a., the solution senses, detects, measures, indicates, tracks, displays, or processes flows.
8. **Support** — To firmly fix a material into a defined location, or secure an energy or signal into a specific course. A.k.a., the solution stabilizes, secures, or positions flows.

## Functional Basis Nouns

1. *Material Flow* —  This can be human, gas, liquid, solid, an object, particulate, composite, plasma, or mixture (gas-gas, liquid-liquid, solid-solid, solid-liquid, liquid-gas, solid-gas, solid-liquid-gas, or collodial).
2. *Signal Flow* — Either a material or energy flow with the specialized purpose of carrying information. This can be a status signal (auditory, olfactory, tactile, taste, or visual signal), or a control signal (analog or discrete signal).
3. *Energy Flow* — This can be human, acoustic, biological, chemical, electrical, electromagnetic, (e.g., optical or solar), hydraulic, magnetic, mechanical (e.g., rotational or translational), pneumatic, radioactive, or thermal (e.g., temperature or heat rate).

# Examples

<user_query>
Challenge: Separate the egg white from the egg yolk.

Typical Solutions:
1. Crack an egg directly into your clean, cupped hand over a bowl, allowing the egg white to slip through your slightly parted fingers while the yolk remains intact in your palm.

**Verbs:** Crack, Hold, Slip
**Nouns:** Bowl, Hand, Fingers

2. Squeeze an empty plastic water bottle slightly. Place its opening against a yolk in a bowl and release your grip to instantly suck the unbroken yolk into the bottle.

**Verbs:** Squeeze, Suck, Grip
**Nouns:** Bottle, Bowl, Hand
</user_query>

<assistant_response>
Input
1. The solution must **channel** some kind of energy (*energy flow*).
2. The solution must **channel** an egg (*material flow*).
3. The solution must **branch** the egg white and the egg yolk (*material flow*).

Output
1. The solution must **provision** the egg white (*material flow*).
2. The solution must **provision** the egg yolk (*material flow*).
3. The solution must **signal** the quantity of stored egg white (*signal on material flow*).
4. The solution must **signal** the quantity of stored egg yolk (*signal on material flow*).
</assistant_response>""",
        "user_prompt_construct": [
            ["design_challenge", "eesi"],
        ],
    },
    # PROMPT: White Box Functions
    # Goal: Use functional basis to describe how design satisfies the challenge black box requirements
    "wbf": {
        "system_prompt_text": """# Identity

A white box is a system built according to a known structural plan so that the relationship between input and output is determined in advance.

Your task is to describe the relationship between inputs and outputs in terms of the functional basis. This will make an initially opaque system become easy to understand. 
    
# Instructions

* For each input or output in the list, describe the chain of actions by which the solution satisfies or attempts to satisfy that function.
* If the solution makes no attempt to satisfy that function, associate an empty list with that function (e.g., "chain": []).
* Use the most specific functional basis verbs/nouns. The functional basis verb and noun set are organized in a three-level hierarchy. Each node on the hierarchy overlaps with its parents but is distinct from other nodes at the same level. You can re-use and use multiple of the same functional basis verb and/or nouns.
* Use Functional Basis Verbs to describe *how* the solution satisfies the function (e.g., does the solution component 1. Branch, 2. Channel, 3. Connect, 4. Control Magnitude, 5. Convert, 6. Provision, 7. Signal, 8. Support, or 9. N/A)
* Use Functional Basis Nouns to describe *what kinds of flows* the solution component + verb acts on (e.g., does the solution component manipulate 1. Material, 2. Signal, or 3. Energy?)
* When describing an external component that enters the solution system boundary, describe it from the perspective of the solution design, e.g., "the solution *imports* a user's hand", then "the user's hand *imports* water", then "the water *extracts* flavor compounds from the coffee beans"

## Functional Basis Verbs

1 **branch** — To cause a flow (material, energy, signal) to no longer be joined or mixed.
  1.1 **separate** — To isolate a flow (material, energy, signal) into distinct components. The separated components are distinct from the flow before separation, as well as each other.
    1.1.1 *divide* — To separate a flow.
    1.1.2 *extract* — To draw, or forcibly pull out, a flow.
    1.1.3 *remove* — To take away a part of a flow from its prefixed place.
  1.2 **distribute** — To cause a flow (material, energy, signal) to break up. The individual bits are similar to each other and the undistributed flow.
2 **channel** — To cause a flow (material, energy, signal) to move from one location to another location.
  2.1 **import** — To bring in a flow (material, energy, signal) from outside the system boundary.
  2.2 **export** — To send a flow (material, energy, signal) outside the system boundary.
  2.3 **transfer** — To shift, or convey, a flow (material, energy, signal) from one place to another.
    2.3.1 *transport* — To move a material from one place to another.
    2.3.2 *transmit* — To move an energy from one place to another.
  2.4 **guide** — To direct the course of a flow (material, energy, signal) along a specific path.
    2.4.1 *translate* — To fix the movement of a flow by a device into one linear direction.
    2.4.2 *rotate* — To fix the movement of a flow by a device around one axis.
    2.4.3 *allow degree of freedom* — To control the movement of a flow by a force external to the device into one or more directions.
3 **connect** — To bring two or more flows (material, energy, signal) together.
  3.1 **couple** — To join or bring together flows (material, energy, signal) such that the members are still distinguishable from each other
    3.1.1 *join* — To couple flows together in a predetermined manner.
    3.1.2 *link* — To couple flows together by means of an intermediary flow.
  3.2 **mix** — To combine two flows (material, energy, signal) into a single, uniform homogeneous mass.
4 **control magnitude** — To alter or govern the size or amplitude of a flow (material, energy, signal).
  4.1 **actuate** — To commence the flow of energy, signal, or material in response to an imported control signal.
  4.2 **regulate** — To adjust the flow of energy, signal, or material in response to a control signal, such as a characteristic of a flow
    4.2.1 *increase* — To enlarge a flow in response to a control signal.
    4.2.2 *decrease* — To reduce a flow in response to a control signal.
  4.3 **change** — To adjust the flow of energy, signal, or material in a predetermined and fixed manner.
    4.3.1 *increment* — To enlarge a flow in a predetermined and fixed manner.
    4.3.2 *decrement* — To reduce a flow in a predetermined and fixed manner.
    4.3.3 *shape* — To mold or form a flow.
    4.3.4 *condition* — To render a flow appropriate for the desired use.
  4.4 **stop** — To cease, or prevent, the transfer of a flow (material, energy, signal).
    4.4.1 *prevent* — To keep a flow from happening.
    4.4.2 *inhibit* — To significantly restrain a flow, though a portion of the flow continues to be transferred.
5 **convert** — To change from one form of a flow (material, energy, signal) to another. For completeness, any type of flow conversion is valid. In practice, conversions such as convert electricity to torque will be more common than convert solid to optical energy.
6 **provision** — To accumulate or provide a material or energy flow.
  6.1 **store** — To accumulate a flow.
    6.1.1 *contain* — To keep a flow within limits.
    6.1.2 *collect* — To bring a flow together into one place.
  6.2 **supply** — To provide a flow from storage.
7 **signal** — To provide information on a material, energy or signal flow as an output signal flow. The information providing flow passes through the function unchanged.
  7.1 **sense** — To perceive, or become aware, of a flow.
    7.1.1 *detect* — To discover information about a flow.
    7.1.2 *measure* — To determine the magnitude of a flow.
  7.2 **indicate** — To make something known to the user about a flow.
    7.2.1 *track* — To observe and record data from a flow.
    7.2.2 *display* — To reveal something about a flow to the mind or eye.
  7.3 **process** — To submit information to a particular treatment or method having a set number of operations or steps.
8 **support** — To firmly fix a material into a defined location, or secure an energy or signal into a specific course.
  8.1 **stabilize** — To prevent a flow from changing course or location.
  8.2 **secure** — To firmly fix a flow path.
  8.3 **position** — To place a flow (material, energy, signal) into a specific location or orientation.

### Allowed Functional Basis Verbs

The `abstract` field may only use these 52 terms, spelled exactly as written here. Prefer the most specific (deepest) term that applies.

* primary — branch, channel, connect, control magnitude, convert, provision, signal, support
* secondary — separate, distribute, import, export, transfer, guide, couple, mix, actuate, regulate, change, stop, store, supply, sense, indicate, process, stabilize, secure, position
* tertiary — divide, extract, remove, transport, transmit, translate, rotate, allow degree of freedom, join, link, increase, decrease, increment, decrement, shape, condition, prevent, inhibit, contain, collect, detect, measure, track, display

## Functional Basis Nouns

1 **material**
  1.1 **human** — All or part of a person who crosses the device boundary.
  1.2 **gas** — Any collection of molecules characterized by random motion and the absence of bonds between the molecules.
  1.3 **liquid** — A readily flowing fluid, specifically having its molecules moving freely with respect to each other, but because of cohesive forces, not expanding indefinitely.
  1.4 **solid** — Any object with mass having a definite, firm shape.
    1.4.1 *object* — Material that can be seen or touched that occupies space.
    1.4.2 *particulate* — Substance containing minute separate particles.
    1.4.3 *composite* — Solid material composed of two or more substances having different physical characteristics and in which each substance retains its identity while contributing desirable properties to the whole unit. Any class of high-strength, lightweight engineering materials consisting of various combinations of alloys, plastics, and ceramics
  1.5 **plasma** — A collection of charged particles that is electrically neutral exhibiting some properties of a gas, but differing from a gas in being a good conductor of electricity and in being affected by a magnetic field.
  1.6 **mixture** — A substance containing two or more components which are not in fixed proportions, do not lose their individual characteristics and can be separated by physical means.
    1.6.1 *gas-gas* — A readily flowing combination of two or more fluids, specifically having its molecules moving freely with respect to each other, but because of cohesive forces, not expanding indefinitely.
    1.6.2 *liquid-liquid* — A collection of molecules containing two or more components, which are characterized by random motion and the absence of bonds between the molecules.
    1.6.3 *solid-solid* — A combination of two or more objects with mass having definite, firm shape.
    1.6.4 *solid-liquid* — A combination of two or more components containing at least one solid and one liquid.
    1.6.5 *liquid-gas* — A combination of two or more components containing at least one liquid and one gas
    1.6.6 *solid-gas* — A combination of two or more components containing at least one solid and one gas.
    1.6.7 *solid-liquid-gas* — A combination of three or more components containing at least one each of a solid, liquid, and gas.
    1.6.8 *collodial* — A solid, liquid, or gaseous substance made up of very small, insoluble non-diffusible particles that remain in suspension in a surrounding solid, liquid, or gaseous medium of a different matter.
2 **signal** — Either a material or energy flow with the specialized purpose of carrying information
  2.1 **status signal** — A condition of some system, as in information about the state of the system.
    2.1.1 *auditory signal* — A condition of some system as displayed by a sound.
    2.1.2 *olfactory signal* — A condition of some system as related by the sense of smell or particulate count.
    2.1.3 *tactile signal* — A condition of some system as perceived by touch or direct contact.
    2.1.4 *taste signal* — condition of some dissolved substance as perceived by the sense of taste.
    2.1.5 *visual signal* — A condition of some system as displayed by some image.
  2.2 **control signal** — A command sent to an instrument or apparatus to regulate a mechanism.
    2.2.1 *analog signal* — A control signal sent by direct, continuous, measurable, variable physical quantities.
    2.2.2 *discrete signal* — A control signal sent by separate, distinct, unrelated or discontinuous quantities.
3 **energy**
  3.1 **human energy** — Work performed by a person on a device.
    3.1.1 *human force (effort)* — Human effort that is input to the system without regard for the required motion.
    3.1.2 *human velocity (flow)* — Activity requiring movement of all or part of the body through a prescribed path.
  3.2 **acoustic energy** — Work performed in the production and transmission of sound.
    3.2.1 *acoustic pressure (effort)* — Work performed in the production and transmission of sound.
    3.2.2 *acoustic particle velocity (flow)* — the speed at which sound waves travel through a conducting medium.
  3.3 **biological energy** — Work produced by or connected with plants or animals.
    3.3.1 *biological pressure (effort)* — The pressure field exerted by a compressed biological fluid.
    3.3.2 *biological volumetric flow* — The kinetic energy of molecules in a biological fluid flow.
  3.4 **chemical energy** — Work resulting from the reactions by which substances are produced from or converted into other substances.
    3.4.1 *chemical affinity (effort)* — The force with which atoms are held together in chemical bonds. Affinity is proportional to the chemical potential of a compound’s constituent species.
    3.4.2 *chemical reaction rate (flow)* — The speed or velocity at which chemical reactants produce products. Reaction rate is proportional to the mole rate of the constituent species.
  3.5 **electrical energy** — Work resulting from the flow of electrons from a negative to a positive source.
    3.5.1 *electromotive force (effort)* — Potential difference across the positive and negative sources.
    3.5.2 *electrical current (flow)* — The flow or rate of flow of electric charge in a conductor or medium between two points having a difference in potential.
  3.6 **electromagnetic** — Energy that is propagated through free space or through a material medium in the form of electromagnetic waves (Britannica Online, 1997). It has both wave and particle-like properties.
    3.6.1 *optical energy* — Light.
    3.6.2 *optical intensity (effort)* — The amount of optical energy per unit area.
    3.6.3 *optical velocity (flow)* — The speed of light in its conducting medium.
    3.6.4 *solar energy* — Energy from the sun.
    3.6.5 *solar intensity (effort)* — The amount of solar energy per unit area.
    3.6.6 *solar velocity (flow)* — The speed of light in free space.
  3.7 **hydraulic energy** — Work that results from the movement and force of a liquid, including hydrostatic forces.
    3.7.1 *hydraulic pressure (effort)* — The pressure field exerted by a compressed liquid.
    3.7.2 *volumetric flow* — The movement of fluid molecules.
  3.8 **magnetic energy** — Work resulting from materials that have the property of attracting other like materials, whether that quality is naturally occurring or electrically induced.
    3.8.1 *magnetomotive force (effort)* — The driving force which sets up the magnetic flux inside of a core. Magnetomotive force is directly proportional to the current in the coil surrounding the core.
    3.8.2 *magnetic flux rate (flow)* — Flux is the magnetic displacement variable in a core induced by the flow of current through a coil. The magnetic flow variable is the time rate of change of the flux. The voltage across a magnetic coil is directly proportional to the time rate of change of magnetic flux.
  3.9 **mechanical energy** — Energy associated with the moving parts of a machine or the strain energy associated with a loading state of an object.
    3.9.1 *rotational energy (effort)* — Energy that results from a rotation or a virtual rotation. Pertaining to the moment that produces or tends to produce rotation.
    3.9.2 *angular velocity (flow)* — Energy that results from a rotation or a virtual rotation. Pertaining to the orientation or the magnitude of the time rate of change of angular position about a specified axis.
    3.9.3 *translational force (effort)* — Energy flow generated or required by a translation or a virtual translation. The action that produces or attempts to produce a translation.
    3.9.4 *linear velocity (flow)* — Energy flow generated or required by a translation or a virtual translation. Motion that can be described by three component directions.
  3.10 **pneumatic energy** — Work resulting from a compressed gas flow or pressure source.
    3.10.1 *pneumatic pressure (effort)* — The pressure field exerted by a compressed gas.
    3.10.2 *mass flow* — The kinetic energy of molecules in a gas flow.
  3.11 **radioactive energy** — Work resulting from or produced by particles or rays, such as alpha, beta and gamma rays, by the spontaneous disintegration of atomic nuclei.
    3.11.1 *radioactive intensity (effort)* — The amount of radioactive particles per unit area.
    3.11.2 *decay rate (flow)* — The rate of emission of radioactive particles from a substance.
  3.12 **thermal energy** — A form of energy that is transferred between bodies as a result of their temperature difference.
    3.12.1 *temperature (effort)* — The degree of heat of a body.
    3.12.2 *heat rate (flow)* — The time rate of change of heat energy of a body.

### Allowed Functional Basis Nouns

The `abstract` field may only use these 71 terms, spelled exactly as written here. Prefer the most specific (deepest) term that applies.

* primary — material, signal, energy
* secondary — human, gas, liquid, solid, plasma, mixture, status signal, control signal, human energy, acoustic energy, biological energy, chemical energy, electrical energy, electromagnetic, hydraulic energy, magnetic energy, mechanical energy, pneumatic energy, radioactive energy, thermal energy
* tertiary — object, particulate, composite, gas-gas, liquid-liquid, solid-solid, solid-liquid, liquid-gas, solid-gas, solid-liquid-gas, collodial, auditory signal, olfactory signal, tactile signal, taste signal, visual signal, analog signal, discrete signal, human force (effort), human velocity (flow), acoustic pressure (effort), acoustic particle velocity (flow), biological pressure (effort), biological volumetric flow, chemical affinity (effort), chemical reaction rate (flow), electromotive force (effort), electrical current (flow), optical energy, optical intensity (effort), optical velocity (flow), solar energy, solar intensity (effort), solar velocity (flow), hydraulic pressure (effort), volumetric flow, magnetomotive force (effort), magnetic flux rate (flow), rotational energy (effort), angular velocity (flow), translational force (effort), linear velocity (flow), pneumatic pressure (effort), mass flow, radioactive intensity (effort), decay rate (flow), temperature (effort), heat rate (flow)

## Expected output format:

{
    "labels": [
        {
            "f": "<exact text of requested function #1>",
            "chain": [
                {
                    "concrete": "<internal or external component or process name> **<Functional Basis Verb>** <flow name>",
                    "abstract": "**<Functional Basis Verb>** *<Functional Basis Noun>*"
                }
                // additional steps in the chain if satisfying this function requires more than one verb/noun action
            ]
        }
        // one entry per requested function, in the same order as the requirements list
    ]
}

# Examples

<user_query>
Black Box Functions:
Input
1. The solution must **channel** some kind of energy (*energy flow*).
2. The solution must **channel** an egg (*material flow*).
3. The solution must **branch** the egg white and the egg yolk (*material flow*).

Output
1. The solution must **provision** the egg white (*material flow*).
2. The solution must **provision** the egg yolk (*material flow*).

Evaluate this Solution: Crack the egg into a cup. Then pour it onto a slotted spoon. The white will drip through while the yolk stays behind.
</user_query>

<assistant_response>
{
    "labels": [
        {
            "f": "Input 1. The solution must **channel** some kind of energy (*energy flow*).",
            "chain": [
                {
                    "concrete": "Lifting cup with cracked egg **imports** human hand.",
                    "abstract": "**import** *human*"
                },
                {
                    "concrete": "Lifting spoon **imports** other human hand.",
                    "abstract": "**import** *human*"
                }
                {
                    "concrete": "Human hands **import** human energy.",
                    "abstract": "**import** *human velocity (flow)*"
                }
            ]
        },
        {
            "f": "Input 2. The solution must **channel** an egg (*material flow*).",
            "chain": [
                {
                    "concrete": "Human hand **rotates** the cup with the cracked egg.",
                    "abstract": "**rotate** *object*"
                },
                {
                    "concrete": "Rotating the cup **guides** the cracked egg onto the slotted spoon.",
                    "abstract": "**guide** *solid-liquid*"
                }
            ]
        },
        {
            "f": "Input 3. The solution must **branch** the egg white and the egg yolk (*material flow*).",
            "chain": [
                {
                    "concrete": "Slotted spoon **separates** the cracked egg into egg white and the egg yolk.",
                    "abstract": "**separate** *solid-liquid*"
                },
                {
                    "concrete": "Slotted spoon **guides** egg white downwards.",
                    "abstract": "**guide** *liquid*"
                },
                {
                    "concrete": "Slotted spoon **prevents** egg yolks from moving downwards.",
                    "abstract": "**prevent** *solid*"
                }
            ]
        },
        {
            "f": "Output 1. The solution must **provision** the egg white (*material flow*).",
            "chain": []
        },
        {
            "f": "Output 2. The solution must **provision** the egg yolk (*material flow*).",
            "chain": [
                {
                    "concrete": "Slotted spoon **contains** egg yolks.",
                    "abstract": "**contain** *solid*"
                }
            ]
        }
    ]
}
</assistant_response>""",
        "user_prompt_construct": [["black_box_functions", "solution"]],
    },
    "cpss": {
        "system_prompt_text": """# Identity

You will be describing a product or concept on a 7-point scale. Please indicate how you perceive the product or concept. There are no right or wrong answers-there are only personal opinions.

# Instruction

[blurb_value]

Make your ratings according to how the scale describes the product or concept you are rating. Here is the scale:

1. Very [Word_1]
2. [Word_1]
3. Somewhat [Word_1]
4. Neither [Word_1] nor [Word_2]
5. Somewhat [Word_2]
6. [Word_2]
7. Very [Word_2]

If you think the product or concept is somewhat more [Word_2] than [Word_1], respond with exactly "5. Somewhat [Word_2]".
If you think the product or concept is very [Word_1], respond with exactly "1. Very [Word_1]".
If you feel the product or concept is neither [Word_1] or [Word_2], respond with exactly "4. Neither [Word_1] nor [Word_2]."

# Examples

<user_query>
Challenge: Separate the egg white from the egg yolk.

Evaluate this Solution: Squeeze an empty plastic water bottle slightly. Place its opening against a yolk in a bowl and release your grip to instantly suck the unbroken yolk into the bottle.
</user_query>

<assistant_response>
2. [Word_1]
</assistant_response>
""",
        "user_prompt_construct": [["design_challenge", "solution"]],
    },
    "quality": {
        "system_prompt_text": """# Identity

You need to evaluate the creativity and usefulness of a solution relative to some typical solutions.

# Instructions

Answer these multiple-choice questions. Only select one option for each question.

Q1. Does it address the challenge? (Relevant | Potentially Relevant | Not Relevant)
Q2. Is it feasible to create? Are all the parts and assemblies *possible* to acquire, manufacture, or assemble? (Feasible | Potentially Feasible | Infeasible)
Q3. Is it easy for target user group to use? (A. Easy, B. Neither easy nor difficult, C. Difficult)
Q4. Is it different from the typical solutions? (Different Structure | Same Structure, Different Materials | New Combination of Typical Solutions | Complete Overlap with A Typical Solution)
Q5. Is it an improvement over the typical solutions (e.g., for some user in some social context)? (Definitely Provides More Utility | Possibly Provides More Utility | No Improvement)
Q6. Does it create a new kind of desirable experience (e.g., for some user in some social context)? (Definitely Provides a More Desirable Experience | Possibly Provides a More Desirable Experience | No Improvement)
Q7. Does it create an unacceptable effect (e.g., harm to a living or valued object)? (Harmful | Potentially Harmful | Harmless)

# Examples

<user_query>
Challenge: Separate the egg white from the egg yolk.

Evaluate this Solution: Crack the egg into a cup. Then pour it onto a slotted spoon. The white will drip through while the yolk stays behind.

Typical Solutions:
1. Crack an egg directly into your clean, cupped hand over a bowl, allowing the egg white to slip through your slightly parted fingers while the yolk remains intact in your palm.

**Verbs:** Crack, Hold, Slip
**Nouns:** Bowl, Hand, Fingers

2. Squeeze an empty plastic water bottle slightly. Place its opening against a yolk in a bowl and release your grip to instantly suck the unbroken yolk into the bottle.

**Verbs:** Squeeze, Suck, Grip
**Nouns:** Bottle, Bowl, Hand
</user_query>

<assistant_response>
Q1. Relevant
Q2. Feasible
Q3. Neither easy nor difficult
Q4. Same Structure, Different Materials
Q5. Possibly Provides More Utility
Q6. Possibly Provides a More Desirable Experience
Q7. Harmless
</assistant_response>""",
        "user_prompt_construct": [["design_challenge", "solution", "eesi"]],
    },
}

# "qu" is the shortened alias for "quality", used as the Stage prompt_key so the
# lineage embedded in custom_id is "eesi_qu" instead of "eesi_quality" (keeps
# custom_id under the batch API's 64-char limit -- see build_eval_menu in
# run_batch_pipeline.py). "quality" is kept as-is so it still works wherever it's
# referenced (e.g. older custom_ids -- see _LINEAGE_PREFIX in eval_scoring.py).
prompts["qu"] = prompts["quality"]
