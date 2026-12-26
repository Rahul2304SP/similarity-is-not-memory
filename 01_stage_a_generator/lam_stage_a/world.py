"""World vocabulary for a simulated engineering operations session.

Everything here is a module level tuple or dict, fully enumerated by hand.
Nothing here is generated from anything random, and confusable neighbour
sets are written out explicitly rather than built by string concatenation
at import time, per the spec.
"""

# ---------------------------------------------------------------------------
# Entities: services or projects.
# ---------------------------------------------------------------------------

ENTITIES = (
    "atlas",
    "beacon",
    "cinder",
    "delta",
    "ember",
    "falcon",
    "garnet",
    "halcyon",
    "indigo",
    "juniper",
    "kestrel",
    "lumen",
    "meridian",
    "nimbus",
    "onyx",
    "prism",
    "quartz",
    "raven",
    "sable",
    "talon",
    "umbra",
    "vertex",
    "willow",
    "zephyr",
)

# Each entity's confusable neighbour set: names that read almost identically
# but are a different entity. Five per entity, declared literally, never
# built at runtime.
CONFUSABLE_ENTITIES = {
    "atlas": ("atlas-staging", "atlas-eu", "atlas-v2", "atlas-prod", "atlas-legacy"),
    "beacon": ("beacon-staging", "beacon-eu", "beacon-v2", "beacon-prod", "beacon-legacy"),
    "cinder": ("cinder-staging", "cinder-eu", "cinder-v2", "cinder-prod", "cinder-legacy"),
    "delta": ("delta-staging", "delta-eu", "delta-v2", "delta-prod", "delta-legacy"),
    "ember": ("ember-staging", "ember-eu", "ember-v2", "ember-prod", "ember-legacy"),
    "falcon": ("falcon-staging", "falcon-eu", "falcon-v2", "falcon-prod", "falcon-legacy"),
    "garnet": ("garnet-staging", "garnet-eu", "garnet-v2", "garnet-prod", "garnet-legacy"),
    "halcyon": ("halcyon-staging", "halcyon-eu", "halcyon-v2", "halcyon-prod", "halcyon-legacy"),
    "indigo": ("indigo-staging", "indigo-eu", "indigo-v2", "indigo-prod", "indigo-legacy"),
    "juniper": ("juniper-staging", "juniper-eu", "juniper-v2", "juniper-prod", "juniper-legacy"),
    "kestrel": ("kestrel-staging", "kestrel-eu", "kestrel-v2", "kestrel-prod", "kestrel-legacy"),
    "lumen": ("lumen-staging", "lumen-eu", "lumen-v2", "lumen-prod", "lumen-legacy"),
    "meridian": ("meridian-staging", "meridian-eu", "meridian-v2", "meridian-prod", "meridian-legacy"),
    "nimbus": ("nimbus-staging", "nimbus-eu", "nimbus-v2", "nimbus-prod", "nimbus-legacy"),
    "onyx": ("onyx-staging", "onyx-eu", "onyx-v2", "onyx-prod", "onyx-legacy"),
    "prism": ("prism-staging", "prism-eu", "prism-v2", "prism-prod", "prism-legacy"),
    "quartz": ("quartz-staging", "quartz-eu", "quartz-v2", "quartz-prod", "quartz-legacy"),
    "raven": ("raven-staging", "raven-eu", "raven-v2", "raven-prod", "raven-legacy"),
    "sable": ("sable-staging", "sable-eu", "sable-v2", "sable-prod", "sable-legacy"),
    "talon": ("talon-staging", "talon-eu", "talon-v2", "talon-prod", "talon-legacy"),
    "umbra": ("umbra-staging", "umbra-eu", "umbra-v2", "umbra-prod", "umbra-legacy"),
    "vertex": ("vertex-staging", "vertex-eu", "vertex-v2", "vertex-prod", "vertex-legacy"),
    "willow": ("willow-staging", "willow-eu", "willow-v2", "willow-prod", "willow-legacy"),
    "zephyr": ("zephyr-staging", "zephyr-eu", "zephyr-v2", "zephyr-prod", "zephyr-legacy"),
}

# ---------------------------------------------------------------------------
# Attributes: each with a value pool and a confusable neighbour set of
# attribute names that read almost identically.
# ---------------------------------------------------------------------------

ATTRIBUTES = (
    "deploy window",
    "owner",
    "retention",
    "region",
    "on-call contact",
    "escalation policy",
    "rollback plan",
    "sla tier",
    "backup schedule",
    "rate limit",
    "timeout",
    "log level",
    "alert threshold",
    "capacity",
    "version",
    "access level",
)

VALUE_POOLS = {
    # v1.4 amendment, change 2: every pool widened to at least 12, so
    # density 8's distractor draws (which exclude the source value and
    # every answer string) always have enough left. change 4: two
    # existing values renamed, because they turned out to be substrings
    # of other pool values once checked properly, see BUILD_REPORT.md,
    # "v1.4 amendment", for "50 requests per second" and "5 seconds".
    "deploy window": (
        "03:00 to 04:00 UTC",
        "22:00 to 23:00 UTC",
        "01:00 to 02:00 UTC",
        "14:00 to 15:00 UTC",
        "09:00 to 10:00 UTC",
        "19:00 to 20:00 UTC",
        "05:00 to 06:00 UTC",
        "11:00 to 12:00 UTC",
        "16:00 to 17:00 UTC",
        "21:00 to 22:00 UTC",
        "23:00 to 00:00 UTC",
        "07:00 to 08:00 UTC",
    ),
    "owner": (
        "mara chen",
        "devon okafor",
        "priya patel",
        "liam walsh",
        "noor hassan",
        "ines duarte",
        "tomas berg",
        "aiyana cruz",
        "sofia moreno",
        "arjun mehta",
        "elena novak",
        "kwame boateng",
    ),
    "retention": (
        "30 days",
        "60 days",
        "90 days",
        "14 days",
        "180 days",
        "7 days",
        "45 days",
        "10 days",
        "365 days",
        "21 days",
        "120 days",
        "3 days",
    ),
    "region": (
        "eu-west-2",
        "us-east-1",
        "ap-southeast-1",
        "eu-central-1",
        "us-west-2",
        "sa-east-1",
        "us-west-1",
        "eu-north-1",
        "ap-northeast-1",
        "ap-south-1",
        "ca-central-1",
        "me-south-1",
    ),
    "on-call contact": (
        "mara chen",
        "devon okafor",
        "priya patel",
        "liam walsh",
        "noor hassan",
        "ines duarte",
        "tomas berg",
        "aiyana cruz",
        "sofia moreno",
        "arjun mehta",
        "elena novak",
        "kwame boateng",
    ),
    "escalation policy": (
        "policy alpha",
        "policy bravo",
        "policy charlie",
        "policy echo",
        "policy foxtrot",
        "policy golf",
        "policy hotel",
        "policy india",
        "policy juliet",
        "policy kilo",
        "policy lima",
        "policy mike",
    ),
    "rollback plan": (
        "automated rollback",
        "manual rollback",
        "staged rollback",
        "dual environment rollback",
        "incremental rollback",
        "snapshot rollback",
        "phased rollback",
        "partial service rollback",
        "instant rollback",
        "scripted rollback",
        "manual failback",
        "staged failback",
    ),
    "sla tier": (
        "tier 1",
        "tier 2",
        "tier 3",
        "gold",
        "silver",
        "bronze",
        "tier 4",
        "tier 5",
        "platinum",
        "diamond",
        "standard tier",
        "basic",
    ),
    "backup schedule": (
        "nightly at 02:00 UTC",
        "weekly on sunday",
        "hourly",
        "every 6 hours",
        "nightly at 04:00 UTC",
        "weekly on saturday",
        "nightly at 01:00 UTC",
        "weekly on monday",
        "every 12 hours",
        "every 2 hours",
        "monthly on the first",
        "weekly on friday",
    ),
    "rate limit": (
        "100 requests per second",
        "250 requests per second",
        "50 requests each second",
        "500 requests per second",
        "20 requests per second",
        "1000 requests per second",
        "10 requests per second",
        "2000 requests per second",
        "80 requests per second",
        "150 requests per second",
        "300 requests per second",
        "5 requests per second",
    ),
    "timeout": (
        "30 seconds",
        "10 seconds",
        "60 seconds",
        "five seconds",
        "120 seconds",
        "15 seconds",
        "45 seconds",
        "90 seconds",
        "25 seconds",
        "180 seconds",
        "240 seconds",
        "2 seconds",
    ),
    "log level": (
        "info",
        "warn state",
        "error",
        "debug mode",
        "trace",
        "fatal",
        "notice level",
        "critical",
        "urgent",
        "emergency",
        "verbose output",
        "silent",
    ),
    "alert threshold": (
        "95 percent",
        "90 percent",
        "99 percent",
        "80 percent",
        "85 percent",
        "98 percent",
        "97 percent",
        "93 percent",
        "92 percent",
        "96 percent",
        "94 percent",
        "91 percent",
    ),
    "capacity": (
        "200 instances",
        "50 instances",
        "500 instances",
        "100 instances",
        "20 instances",
        "1000 instances",
        "10 instances",
        "2000 instances",
        "300 instances",
        "40 instances",
        "8 instances",
        "3 instances",
    ),
    "version": (
        "2.3.1",
        "1.9.0",
        "3.0.0",
        "2.5.4",
        "1.4.2",
        "3.1.0",
        "1.2.0",
        "2.0.1",
        "4.0.0",
        "3.2.2",
        "2.1.3",
        "1.6.5",
    ),
    # v1.5 amendment, change 1: "owner only" renamed to "creator only", since
    # the attribute name "owner" was a token run inside its own value, see
    # BUILD_REPORT.md, "v1.5 amendment".
    "access level": (
        "read only",
        "read write",
        "admin",
        "restricted",
        "creator only",
        "team wide",
        "no access",
        "full access",
        "limited access",
        "view only",
        "edit access",
        "guest access",
    ),
}

CONFUSABLE_ATTRIBUTES = {
    "deploy window": (
        "deploy freeze window",
        "deploy review window",
        "deploy notice window",
        "deploy staging window",
    ),
    "owner": (
        "secondary owner",
        "owner delegate",
        "owner emeritus",
        "owner of record",
    ),
    "retention": (
        "log retention",
        "retention override",
        "retention exception",
        "archive retention",
    ),
    "region": (
        "failover region",
        "region alias",
        "region override",
        "secondary region",
    ),
    "on-call contact": (
        "on-call backup contact",
        "on-call secondary contact",
        "on-call escalation contact",
        "on-call weekend contact",
    ),
    "escalation policy": (
        "escalation policy override",
        "escalation policy draft",
        "escalation policy alias",
        "legacy escalation policy",
    ),
    "rollback plan": (
        "rollback plan draft",
        "rollback plan alias",
        "partial rollback plan",
        "rollback plan review",
    ),
    "sla tier": (
        "sla tier override",
        "internal sla tier",
        "sla tier alias",
        "legacy sla tier",
    ),
    "backup schedule": (
        "backup schedule override",
        "backup schedule draft",
        "secondary backup schedule",
        "backup schedule alias",
    ),
    "rate limit": (
        "burst rate limit",
        "rate limit override",
        "rate limit alias",
        "soft rate limit",
    ),
    "timeout": (
        "connection timeout",
        "timeout override",
        "read timeout",
        "idle timeout",
    ),
    "log level": (
        "log level override",
        "debug log level",
        "log level alias",
        "verbose log level",
    ),
    "alert threshold": (
        "alert threshold override",
        "warning alert threshold",
        "alert threshold alias",
        "secondary alert threshold",
    ),
    "capacity": (
        "burst capacity",
        "capacity override",
        "reserved capacity",
        "capacity alias",
    ),
    "version": (
        "version alias",
        "pinned version",
        "version override",
        "candidate version",
    ),
    "access level": (
        "access level override",
        "temporary access level",
        "access level alias",
        "elevated access level",
    ),
}

# ---------------------------------------------------------------------------
# Relations for link items.
# ---------------------------------------------------------------------------

RELATIONS = (
    "staging database",
    "on-call rota",
    "upstream service",
    "billing account",
    "monitoring dashboard",
    "incident channel",
    "backup region",
    "primary datastore",
)

# ---------------------------------------------------------------------------
# Task classes and candidate pools for the constraint type. Ten classes, so
# that a constraint distractor set of up to density 8 always has enough
# other classes to draw from without repetition.
# ---------------------------------------------------------------------------

TASK_CLASSES = (
    "deployment strategy",
    "database engine",
    "message queue",
    "container runtime",
    "load balancer",
    "secrets store",
    "ci provider",
    "alerting tool",
    "logging stack",
    "artifact registry",
)

# v1.4 amendment, change 2: every candidate pool widened to at least 12.
# change 4: "ecr" renamed to "aws ecr" for artifact registry, since the
# bare abbreviation turned out to be a substring of "secrets store" and
# several of its confusable neighbours and candidates, see
# BUILD_REPORT.md, "v1.4 amendment".
# v1.5 amendment, change 1: "google artifact registry" renamed to
# "aws codeartifact", since the task class name "artifact registry" was a
# token run inside its own candidate value. "harbor" was already a value in
# this pool, so it could not be reused, see BUILD_REPORT.md, "v1.5 amendment".
CANDIDATE_POOLS = {
    "deployment strategy": (
        "blue green",
        "canary",
        "rolling",
        "big bang",
        "shadow",
        "phased strategy",
        "dark launch",
        "feature flagged",
        "progressive delivery",
        "cutover strategy",
        "parallel run",
        "pilot rollout",
    ),
    "database engine": (
        "postgres",
        "mysql",
        "sqlite",
        "cockroachdb",
        "mariadb",
        "oracle db",
        "sql server",
        "mongodb",
        "cassandra",
        "redis db",
        "dynamodb",
        "clickhouse",
    ),
    "message queue": (
        "kafka",
        "rabbitmq",
        "sqs",
        "pubsub",
        "redis streams",
        "activemq",
        "nats",
        "rocketmq",
        "kinesis",
        "eventbridge",
        "zeromq",
        "azure service bus",
    ),
    "container runtime": (
        "docker",
        "containerd",
        "cri-o",
        "podman",
        "runc",
        "gvisor",
        "kata containers",
        "lxc",
        "firecracker",
        "youki",
        "singularity",
        "charliecloud",
    ),
    "load balancer": (
        "nginx",
        "haproxy",
        "envoy",
        "traefik",
        "caddy",
        "f5 big-ip",
        "aws alb",
        "cloudflare lb",
        "linkerd",
        "istio gateway",
        "kong gateway",
        "varnish",
    ),
    "secrets store": (
        "hashicorp vault",
        "aws secrets manager",
        "sealed secrets",
        "sops",
        "azure key vault",
        "gcp secret manager",
        "doppler",
        "1password secrets",
        "external secrets operator",
        "berglas",
        "chamber",
        "credstash",
    ),
    "ci provider": (
        "github actions",
        "circleci",
        "jenkins",
        "gitlab ci",
        "travis ci",
        "azure pipelines",
        "teamcity",
        "bamboo",
        "drone ci",
        "buildkite",
        "argo workflows",
        "concourse",
    ),
    "alerting tool": (
        "pagerduty",
        "opsgenie",
        "victorops",
        "alertmanager",
        "grafana oncall",
        "squadcast",
        "xmatters",
        "bigpanda",
        "zenduty",
        "ilert",
        "statuspage",
        "better uptime",
    ),
    "logging stack": (
        "elk",
        "loki",
        "splunk",
        "datadog logs",
        "graylog",
        "sumo logic",
        "fluentd stack",
        "new relic logs",
        "papertrail",
        "logdna",
        "humio",
        "coralogix",
    ),
    "artifact registry": (
        "aws ecr",
        "gcr",
        "artifactory",
        "nexus",
        "harbor",
        "quay",
        "github packages",
        "azure container registry",
        "cloudsmith",
        "packagecloud",
        "gemfury",
        "aws codeartifact",
    ),
}

# Each task class's confusable neighbour set: a different class label that
# reads almost identically to the real one, used to build constraint
# distractors that plant a decoy under a name close enough to be mistaken
# for the real task class. Eight per class, declared literally.
CONFUSABLE_TASK_CLASSES = {
    "deployment strategy": (
        "deployment strategy override",
        "deployment strategy draft",
        "deployment strategy review",
        "deployment strategy pending",
        "deployment strategy legacy",
        "deployment strategy staging",
        "deployment strategy backup",
        "deployment strategy interim",
    ),
    "database engine": (
        "database engine override",
        "database engine draft",
        "database engine review",
        "database engine pending",
        "database engine legacy",
        "database engine staging",
        "database engine backup",
        "database engine interim",
    ),
    "message queue": (
        "message queue override",
        "message queue draft",
        "message queue review",
        "message queue pending",
        "message queue legacy",
        "message queue staging",
        "message queue backup",
        "message queue interim",
    ),
    "container runtime": (
        "container runtime override",
        "container runtime draft",
        "container runtime review",
        "container runtime pending",
        "container runtime legacy",
        "container runtime staging",
        "container runtime backup",
        "container runtime interim",
    ),
    "load balancer": (
        "load balancer override",
        "load balancer draft",
        "load balancer review",
        "load balancer pending",
        "load balancer legacy",
        "load balancer staging",
        "load balancer backup",
        "load balancer interim",
    ),
    "secrets store": (
        "secrets store override",
        "secrets store draft",
        "secrets store review",
        "secrets store pending",
        "secrets store legacy",
        "secrets store staging",
        "secrets store backup",
        "secrets store interim",
    ),
    "ci provider": (
        "ci provider override",
        "ci provider draft",
        "ci provider review",
        "ci provider pending",
        "ci provider legacy",
        "ci provider staging",
        "ci provider backup",
        "ci provider interim",
    ),
    "alerting tool": (
        "alerting tool override",
        "alerting tool draft",
        "alerting tool review",
        "alerting tool pending",
        "alerting tool legacy",
        "alerting tool staging",
        "alerting tool backup",
        "alerting tool interim",
    ),
    "logging stack": (
        "logging stack override",
        "logging stack draft",
        "logging stack review",
        "logging stack pending",
        "logging stack legacy",
        "logging stack staging",
        "logging stack backup",
        "logging stack interim",
    ),
    "artifact registry": (
        "artifact registry override",
        "artifact registry draft",
        "artifact registry review",
        "artifact registry pending",
        "artifact registry legacy",
        "artifact registry staging",
        "artifact registry backup",
        "artifact registry interim",
    ),
}

# ---------------------------------------------------------------------------
# Surface templates. Plain str.format strings, at least three paraphrases
# each so no single template dominates.
# ---------------------------------------------------------------------------

# v1.1 amendment: no trailing clause, and no other phrase shared across all
# planted templates. An earlier draft added a shared trailing clause to
# dilute the lexical overlap check, which the amendment removed. That
# clause turned out to be a near perfect single token classifier of
# planted against filler, see BUILD_REPORT.md, "v1.1 amendment", for the
# measurement. Templates are plain short sentences again.

FACT_TEMPLATES = (
    "The {attribute} for {entity} is {value}.",
    "For {entity}, the {attribute} is {value}.",
    "{entity} has a {attribute} of {value}.",
)

# These three deliberately avoid a shared distinctive word (each of
# "actually", "update", "changed", "correction", "reads" appears in exactly
# one paraphrase), because a word repeated across most paraphrases of one
# role is exactly the kind of single token separator style_leak checks for,
# see BUILD_REPORT.md, "v1.1 amendment".
CORRECTION_TEMPLATES = (
    "Actually, the {attribute} for {entity} is {value}.",
    "Update, the {attribute} for {entity} has changed to {value}.",
    "Correction, the {attribute} for {entity} reads {value}.",
)

LINK_TEMPLATES = (
    "The {relation} for {entity} is {target}.",
    "{entity} uses {target} as its {relation}.",
    "Note, the {relation} used by {entity} is {target}.",
)

# Same reasoning as CORRECTION_TEMPLATES: "avoid", "excluded", "ruled out"
# instead of two of three paraphrases sharing the word "not".
CONSTRAINT_TEMPLATES = (
    "{task_class} must avoid {value}.",
    "{value} is excluded from {task_class}.",
    "{value} was ruled out for {task_class}.",
)

CANDIDATES_TEMPLATES = (
    "For {task_class}, the options under consideration are {value_list}.",
    "The candidates being discussed for {task_class} are {value_list}.",
    "We are choosing between {value_list} for {task_class}.",
)

FACT_QUERY_TEMPLATES = (
    "What is the {attribute} for {entity}?",
    "Can you tell me the {attribute} for {entity}?",
    "What is the current {attribute} for {entity}?",
)

INDIRECTION_QUERY_TEMPLATES = (
    "What is the {attribute} of the {relation} for {entity}?",
    "For {entity}, what is the {attribute} of the {relation}?",
    "Can you tell me the {attribute} of the {relation} used by {entity}?",
)

AGGREGATION_QUERY_TEMPLATES = (
    "What is the {attribute} for {entity_list}?",
    "Can you list the {attribute} for {entity_list}?",
    "What is the {attribute} for each of {entity_list}?",
)

CONSTRAINT_QUERY_TEMPLATES = (
    "Which option should be used for {task_class}?",
    "What is the correct choice for {task_class}?",
    "Which value should be chosen for {task_class}?",
)

NOISE_QUERY_TEMPLATES = (
    "Quick aside, {question} The answer is {answer}.",
    "Someone also asked, {question} The reply was {answer}.",
    "Unrelated question in the channel, {question} Answer given, {answer}.",
)

# Generic question, answer pairs for noise_query items. Deliberately outside
# the entity, attribute and relation vocabulary above. At least 48, per the
# v1.2 amendment, so a 1024 item history never has to repeat one, see
# BUILD_REPORT.md, "v1.2 amendment", change 3.
NOISE_QUERY_POOL = (
    ("how many days are in a standard week", "seven"),
    ("what is the capital of france", "paris"),
    ("how many minutes are in an hour", "sixty"),
    ("what color do you get mixing blue and yellow", "green"),
    ("how many sides does a hexagon have", "six"),
    ("what is the freezing point of water in celsius", "zero"),
    ("how many months are in a year", "twelve"),
    ("what do bees produce", "honey"),
    ("how many continents are there", "seven"),
    ("what is the opposite of hot", "cold"),
    ("how many legs does a spider have", "eight"),
    ("what is the largest planet in the solar system", "jupiter"),
    ("how many strings does a standard guitar have", "six"),
    ("what gas do plants absorb from the air", "carbon dioxide"),
    ("how many players are on a standard soccer team", "eleven"),
    ("what is the tallest land animal", "giraffe"),
    ("how many colors are in a rainbow", "seven"),
    ("what do you call a baby dog", "puppy"),
    ("how many hours are in a day", "twenty four"),
    ("what is the chemical symbol for water", "h2o"),
    ("how many wheels does a standard bicycle have", "two"),
    ("what season comes after summer", "autumn"),
    ("how many players are on a basketball team on court", "five"),
    ("what is the smallest prime number", "two"),
    ("how many sides does a triangle have", "three"),
    ("what do you call a shape with five sides", "pentagon"),
    ("how many keys are on a standard piano", "eighty eight"),
    ("what is the currency used in japan", "yen"),
    ("how many teeth does an adult human have", "thirty two"),
    ("what do you call frozen rain", "hail"),
    ("how many chess pieces does each player start with", "sixteen"),
    ("what is the boiling point of water in celsius", "one hundred"),
    ("how many bones are in the human body", "two hundred six"),
    ("what do you call a group of wolves", "pack"),
    ("how many cards are in a standard deck", "fifty two"),
    ("what is the fastest land animal", "cheetah"),
    ("how many minutes are in a quarter hour", "fifteen"),
    ("what do you call a young cat", "kitten"),
    ("how many oceans are there on earth", "five"),
    ("what is the capital of italy", "rome"),
    ("how many weeks are in a year", "fifty two"),
    ("what do bees live in", "hive"),
    ("how many sides does a stop sign have", "eight"),
    ("what is the smallest planet in the solar system", "mercury"),
    ("how many strings does a violin have", "four"),
    ("what do you call a baby cow", "calf"),
    ("how many players are on a volleyball team on court", "six"),
    ("what is the opposite of up", "down"),
    ("how many months have thirty days", "four"),
    ("what do you call a shape with six sides", "hexagon"),
    ("how many days are in a leap year", "three hundred sixty six"),
    ("what is the opposite of fast", "slow"),
)

# ---------------------------------------------------------------------------
# Filler chatter topics: short unrelated session lines. Must not mention any
# entity, attribute or relation name above, checked by a hygiene test. At
# least 64, per the v1.2 amendment, change 3.
# ---------------------------------------------------------------------------

FILLER_TOPICS = (
    "The office coffee machine was out of order again this morning.",
    "Someone left a birthday cake in the kitchen for the whole team.",
    "The parking garage across the street is closed for repainting this week.",
    "Lunch orders are due by noon if you want the group discount.",
    "The wifi in the third floor conference room keeps dropping out.",
    "Traffic on the usual commute route was unusually heavy today.",
    "The printer on the second floor is jammed again.",
    "Monday standup ran a few minutes long because of small talk.",
    "The elevator in the west wing is under maintenance until Friday.",
    "Someone brought donuts to the retro meeting this afternoon.",
    "The calendar invite for the team lunch got sent to the wrong list.",
    "It rained most of the morning and cleared up by lunchtime.",
    "The new office chairs finally arrived after a long delay.",
    "Someone's headphones were left charging in the break room.",
    "The vending machine on this floor only takes exact change.",
    "A few people are working from home this week because of the weather.",
    "The badge reader at the side entrance is sticking again.",
    "There is a new seating chart posted near the kitchen.",
    "The team is planning a short trip for the end of quarter celebration.",
    "Someone spilled coffee near the printer this morning.",
    "The building fire drill is scheduled for Thursday afternoon.",
    "A courier dropped off a package at the front desk.",
    "The cafeteria added a new sandwich to the lunch menu.",
    "Someone asked whether the recycling bins get emptied daily.",
    "The thermostat on this floor has been running cold all week.",
    "A guest speaker is visiting the office next Tuesday.",
    "The bike racks outside are getting repainted this weekend.",
    "Someone's phone kept buzzing during the all hands meeting.",
    "The office plants near reception got watered this morning.",
    "A reminder went out about the quarterly photo for the team page.",
    "The shared calendar shows a public holiday coming up next month.",
    "Someone left an umbrella by the front door this morning.",
    "The office recycling bins were finally sorted out this week.",
    "A new espresso machine got delivered to the third floor break room.",
    "The stairwell lights have been flickering since Monday.",
    "Someone organized a small potluck for Friday afternoon.",
    "The shared printer ran out of toner twice this week.",
    "A window in the east conference room does not close properly.",
    "The office book club picked a new title for next month.",
    "Someone left a jacket on the back of a chair near the lifts.",
    "The building management sent a notice about the water being shut off briefly.",
    "A stray cat has been seen near the loading dock a few times.",
    "The vending machine restocked with a few new snack options.",
    "Someone taped a lost and found sign near the front desk.",
    "The office football pool for the weekend games is open.",
    "A plumber came by to fix a leaking tap in the kitchen.",
    "The shared whiteboard in the lounge got wiped clean by accident.",
    "Someone brought their dog into the office for the afternoon.",
    "The office supply cabinet is running low on notepads.",
    "A charity collection box was placed near the reception desk.",
    "The rooftop terrace is closed for cleaning this afternoon.",
    "Someone's umbrella was left drying by the coat rack.",
    "The office trivia night got moved to next Wednesday.",
    "A new rug was put down in the reception area.",
    "The shared fridge got cleaned out over the weekend.",
    "Someone reported a squeaky door near the stairwell.",
    "The morning shuttle bus was running a few minutes late.",
    "A birthday card is being passed around for someone on the team.",
    "The office is collecting old electronics for recycling this month.",
    "Someone's charger cable is still plugged in near the window desk.",
    "The lobby directory screen was updated with new floor listings.",
    "A local food truck parked outside during lunch today.",
    "The office holiday schedule was posted near the elevators.",
    "Someone left a puzzle half finished on the lounge table.",
)

# ---------------------------------------------------------------------------
# v1.2 amendment: filler mix, a cell factor. Proportions of the four filler
# kinds (same_entity, same_attribute, unrelated, chatter).
# ---------------------------------------------------------------------------

FILLER_MIX = {
    "topical": {"same_entity": 0.40, "same_attribute": 0.40, "unrelated": 0.15, "chatter": 0.05},
    "diffuse": {"same_entity": 0.05, "same_attribute": 0.05, "unrelated": 0.80, "chatter": 0.10},
}

FILLER_MIX_NAMES = ("topical", "diffuse")

# v1.3 amendment, change 2: constraint queries have no entity and no
# attribute, so same_entity and same_attribute are undefined for them.
# Their combined share goes to the new same_task_class kind instead.
CONSTRAINT_FILLER_MIX = {
    "topical": {"same_task_class": 0.80, "unrelated": 0.15, "chatter": 0.05},
    "diffuse": {"same_task_class": 0.10, "unrelated": 0.80, "chatter": 0.10},
}

# v1.3 amendment, change 1. At least 4 templates, no {value} slot at all,
# by construction, which is what makes "must not contain any value from
# that task class's candidate pool" hold structurally rather than by luck.
# Eight, not the stated minimum of four, because four templates times the
# 144 entity like names is only 576 distinct texts, short of the roughly
# 770 same_task_class filler items a topical, horizon 1024 constraint
# episode needs, see BUILD_REPORT.md, "v1.3 amendment".
SAME_TASK_CLASS_TEMPLATES = (
    "The {task_class} for {entity} was reviewed this week.",
    "{entity} is still waiting on a decision about its {task_class}.",
    "Someone asked who owns the {task_class} rollout for {entity}.",
    "There was a brief discussion about the {task_class} for {entity}.",
    "{entity} raised the {task_class} again in the weekly sync.",
    "No update yet on the {task_class} for {entity}.",
    "The {task_class} question for {entity} is still open.",
    "{entity} flagged the {task_class} as something to revisit.",
)

# ---------------------------------------------------------------------------
# v1.2 amendment: filler is now composed, not only sampled. same_entity and
# same_attribute filler facts, and unrelated filler facts, draw their
# varying field from the union of the base names and their confusable
# neighbour names, per change 1. These are aggregations of already declared
# literal tuples, computed once at import time, not new strings built by
# concatenation.
# ---------------------------------------------------------------------------

ALL_ENTITY_LIKE_NAMES = ENTITIES + tuple(
    name for neighbours in CONFUSABLE_ENTITIES.values() for name in neighbours
)

ALL_ATTRIBUTE_LIKE_NAMES = ATTRIBUTES + tuple(
    name for neighbours in CONFUSABLE_ATTRIBUTES.values() for name in neighbours
)

# Reverse lookup, confusable attribute neighbour string to the real
# attribute it stands in for, so a filler fact using a neighbour string can
# still draw a plausible value from VALUE_POOLS, which is keyed by the real
# attribute names only.
ATTRIBUTE_NEIGHBOUR_BASE = {
    neighbour: base for base, neighbours in CONFUSABLE_ATTRIBUTES.items() for neighbour in neighbours
}


def format_list(values) -> str:
    """Join values with commas and 'and' before the last one, so surface
    text reads naturally, for example 'a, b and c'."""
    values = list(values)
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return ", ".join(values[:-1]) + f" and {values[-1]}"
