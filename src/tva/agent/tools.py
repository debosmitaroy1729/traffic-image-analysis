"""Tools the agent can call. Each wraps a capability and operates on a shared
Context, returning a short text observation. Violations found by any check are
collected on ctx.violations so evidence + the UI can show them all."""

from dataclasses import dataclass, field

from tva.perception import actor_graph
from tva.perception.actor_graph import ALL_VEHICLES, TWO_WHEELERS
from tva.scene.classifier import classify_scene
from tva.scene.enhance import preprocess
from tva.scene.tiling import detect_adaptive
from tva.violations import triple


@dataclass
class Context:
    image: object
    camera_id: str
    timestamp: str
    scene: str = ""
    counts: dict = field(default_factory=dict)
    actors: list = field(default_factory=list)
    plates: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    laws: list = field(default_factory=list)
    records: list = field(default_factory=list)


class Tool:
    name = ""
    description = ""

    def run(self, ctx, args):
        raise NotImplementedError


class Perceive(Tool):
    name = "perceive"
    description = "Detect vehicles + people and build the actor graph. Call FIRST."

    def __init__(self, detector, pose):
        self.detector = detector
        self.pose = pose

    def run(self, ctx, args):
        ctx.scene = classify_scene(ctx.image)
        proc = preprocess(ctx.image, ctx.scene)
        dets, tiled = detect_adaptive(self.detector, proc)
        vehicles = [d for d in dets if d.cls_name in ALL_VEHICLES]
        persons = self.pose.detect(proc)
        ctx.actors = actor_graph.build(vehicles, persons)
        counts = {}
        for d in dets:
            counts[d.cls_name] = counts.get(d.cls_name, 0) + 1
        ctx.counts = counts
        two = sum(1 for a in ctx.actors if a.vehicle.cls_name in TWO_WHEELERS)
        return (f"scene={ctx.scene}{' (tiled)' if tiled else ''}; "
                f"detections {counts or 'none'}; two-wheelers={two}")


class CheckHelmet(Tool):
    name = "check_helmet"
    description = "Check each rider on a two-wheeler for a helmet. Needs perceive first."

    def __init__(self, helmet_model, vlm):
        self.helmet_model = helmet_model    # local with/without-helmet model
        self.vlm = vlm                       # VLMClient with the helmet role

    def run(self, ctx, args):
        if not ctx.actors:
            return "no actors yet - call perceive first"
        from tva.violations.helmet import check_helmet
        viols = check_helmet(ctx.image, ctx.actors, self.helmet_model, self.vlm)
        ctx.violations += viols
        return f"{len(viols)} helmet violation(s)" if viols else "no helmet violations"


class CheckTripleRiding(Tool):
    name = "check_triple_riding"
    description = "Check two-wheelers for 3+ riders. Needs perceive first."

    def __init__(self, counter):
        self.counter = counter

    def run(self, ctx, args):
        if not ctx.actors:
            return "no actors yet - call perceive first"
        _, viols = triple.check(ctx.image, ctx.actors, self.counter)
        ctx.violations += viols
        return "; ".join(v.note for v in viols) or "no triple-riding found"


class CheckSeatbelt(Tool):
    name = "check_seatbelt"
    description = ("Check the driver / front occupant of a car, truck or bus for "
                   "a seat belt. Needs perceive first.")

    def __init__(self, vlm):
        self.vlm = vlm                       # VLMClient with the seat-belt role

    def run(self, ctx, args):
        if not ctx.actors:
            return "no actors yet - call perceive first"
        from tva.violations.seatbelt import check_seatbelt
        viols = check_seatbelt(ctx.image, ctx.actors, self.vlm)
        ctx.violations += viols
        return f"{len(viols)} seatbelt violation(s)" if viols else "no seatbelt violations"


class CheckPhone(Tool):
    name = "check_phone_use"
    description = ("Check whether the driver/rider is using a mobile phone. "
                   "Needs perceive first.")

    def __init__(self, vlm):
        self.vlm = vlm                       # VLMClient with the phone role

    def run(self, ctx, args):
        if not ctx.actors:
            return "no actors yet - call perceive first"
        from tva.violations.phone import check_phone_use
        viols = check_phone_use(ctx.image, ctx.actors, self.vlm)
        ctx.violations += viols
        return f"{len(viols)} phone-use violation(s)" if viols else "no phone use"


class CheckOrientation(Tool):
    name = "check_orientation"
    description = ("Check whether a STOPPED vehicle is facing against the legal "
                   "direction of travel (static wrong-way). Needs perceive first.")

    def __init__(self, vlm, expected_dir):
        self.vlm = vlm                       # VLMClient with the orientation role
        self.expected_dir = expected_dir     # camera travel_dir, or None

    def run(self, ctx, args):
        if self.expected_dir is None:
            return "no legal direction for this camera - skip"
        if not ctx.actors:
            return "no actors yet - call perceive first"
        from tva.violations.orientation import check_orientation
        viols = check_orientation(ctx.image, ctx.actors, self.expected_dir, self.vlm)
        ctx.violations += viols
        return f"{len(viols)} wrong-facing vehicle(s)" if viols else "orientation ok"


class ReadPlates(Tool):
    name = "read_plates"
    description = "Detect + read license plates and link each to its vehicle."

    def __init__(self, reader):
        self.reader = reader

    def run(self, ctx, args):
        from tva.pipeline import linking
        ctx.plates = self.reader.read(ctx.image)
        linking.link_plates(ctx.actors, ctx.plates)
        return "plates: " + (", ".join(f"{p.text}({p.conf:.2f})" for p in ctx.plates) or "none")


class LookupRule(Tool):
    name = "lookup_rule"
    description = "Retrieve the traffic law + fine for a violation. Input: {\"query\": \"...\"}."

    def __init__(self, store):
        self.store = store

    def run(self, ctx, args):
        hits = self.store.query(args.get("query", ""), k=1)
        law = hits[0][0] if hits else "no rule found"
        ctx.laws.append(law)
        return law.split("\n")[0]


class GenerateEvidence(Tool):
    name = "generate_evidence"
    description = "Bundle all detected violations into evidence records. Call last."

    def __init__(self, store):
        self.store = store

    def run(self, ctx, args):
        if not ctx.violations:
            return "no violations -> no evidence"
        ts = ctx.timestamp
        for i, v in enumerate(ctx.violations, 1):
            rec_id = f"{ctx.camera_id}_{ts.replace(':', '').replace(' ', '_')}_{i}"
            crop = ctx.image[max(0, v.y1):v.y2, max(0, v.x1):v.x2]
            self.store.save(crop, v, ctx.camera_id, ts, rec_id)
            ctx.records.append(rec_id)
        return f"{len(ctx.records)} evidence record(s) saved"
