#!/usr/bin/env bash
# Engram's 4 backing services on a cluster node, without Docker (Singularity).
#
#   scripts/cluster/services.sh start    # start PostgreSQL, Neo4j, Redis, Temporal; wait until ready
#   scripts/cluster/services.sh status   # which are up
#   scripts/cluster/services.sh stop     # stop them (data kept)
#   scripts/cluster/services.sh sql "show server_encoding"   # one SQL statement as postgres
#
# Same images and settings as docker-compose.local.yml (images from
# pull_images.sh): Temporal server 1.30.4 keeps its state in this stack's
# PostgreSQL (databases temporal + temporal_visibility, schema set up by the
# admin-tools image, namespace engram-local), exactly as on the laptop.
# Differences: no Temporal web UI; Neo4j without the APOC plugin (Engram's
# code does not use APOC) and without Neo4j's anonymous usage report.
# (The Temporal CLI's single-process server was tried first, 2026-12-13: its
# SQLite file on the /SAN network drive failed under load - "interrupted (9)",
# "context deadline exceeded" - and storing stalled.)
# Services run as the current user on this node and listen on 127.0.0.1 only.
# Each container gets its image's own UTF-8 locale: Singularity would otherwise
# pass the job's locale (often C), and PostgreSQL would then create its
# databases as SQL_ASCII instead of UTF8 (Docker uses the image's en_US.utf8).
# They live as long as the job; their data stays in ENGRAM_STACK_DIR.
#
# Run it inside an SGE job (never on the login node), from any folder.
# Settings (environment variables):
#   ENGRAM_STACK_DIR       data, logs, pid files (default <workspace>/stacks/default)
#   ENGRAM_LOCAL_ENV_FILE  secrets file (default <repo>/.env.local): POSTGRES_PASSWORD,
#                          ENGRAM_DB_PASSWORD, NEO4J_ADMIN_PASSWORD
#   ENGRAM_IMAGES_DIR      .sif images (default <workspace>/envs/images)
#   ports: ENGRAM_PG_PORT 5433, ENGRAM_NEO4J_BOLT_PORT 7688, ENGRAM_NEO4J_HTTP_PORT 7475,
#          ENGRAM_REDIS_PORT 6380, ENGRAM_TEMPORAL_PORT 7233 (defaults = the laptop's,
#          which config.local.yaml expects). Temporal's other ports follow its
#          frontend port P as in its defaults: P+1 history, P+2 matching,
#          P+6 worker, P+10 HTTP; membership M, M+1, M+2, M+6 with
#          M = ENGRAM_TEMPORAL_MEMBERSHIP_PORT (default P-300, Temporal's own default).
set -euo pipefail

cmd="${1:-}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace="$(cd "$repo_root/../.." && pwd)"
stack="${ENGRAM_STACK_DIR:-$workspace/stacks/default}"
images="${ENGRAM_IMAGES_DIR:-$workspace/envs/images}"
env_file="${ENGRAM_LOCAL_ENV_FILE:-$repo_root/.env.local}"
pg_port="${ENGRAM_PG_PORT:-5433}"
bolt_port="${ENGRAM_NEO4J_BOLT_PORT:-7688}"
neo4j_http_port="${ENGRAM_NEO4J_HTTP_PORT:-7475}"
redis_port="${ENGRAM_REDIS_PORT:-6380}"
temporal_port="${ENGRAM_TEMPORAL_PORT:-7233}"
temporal_member_port="${ENGRAM_TEMPORAL_MEMBERSHIP_PORT:-$((temporal_port - 300))}"
run="$stack/run"
logs="$stack/logs"

trim() { local s="$1"; s="${s#"${s%%[![:space:]]*}"}"; s="${s%"${s##*[![:space:]]}"}"; printf '%s' "$s"; }

# Read one KEY's value from the secrets file (same rules as local.sh); never printed.
secret() {
    local want="$1" line key
    while IFS= read -r line || [ -n "$line" ]; do
        line="$(trim "$line")"
        case "$line" in ''|'#'*) continue ;; esac
        [[ "$line" == *=* ]] || continue
        key="$(trim "${line%%=*}")"
        if [ "$key" = "$want" ]; then trim "${line#*=}"; return 0; fi
    done < "$env_file"
    echo "missing $want in $env_file" >&2
    return 1
}

port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

wait_port() {  # name port seconds
    local i
    for ((i = 0; i < $3; i++)); do
        if port_open "$2"; then echo "  $1 ready on 127.0.0.1:$2 (${i}s)"; return 0; fi
        sleep 1
    done
    echo "  $1 NOT ready on 127.0.0.1:$2 after $3 s; log: $logs/$1.log" >&2
    tail -n 20 "$logs/$1.log" >&2 || true
    return 1
}

alive() { [ -f "$run/$1.pid" ] && kill -0 "$(cat "$run/$1.pid")" 2>/dev/null; }

start_postgres() {
    mkdir -p "$stack/postgres" "$run/postgres" "$stack/initdb"
    # The init script runs once, on an empty data folder (as in Docker).
    tr -d '\r' < "$repo_root/deploy/postgres/init/01-databases.sh" > "$stack/initdb/01-databases.sh"
    chmod +x "$stack/initdb/01-databases.sh"   # executed, not sourced (as in docker-compose)
    SINGULARITYENV_POSTGRES_PASSWORD="$(secret POSTGRES_PASSWORD)" \
    SINGULARITYENV_ENGRAM_DB_PASSWORD="$(secret ENGRAM_DB_PASSWORD)" \
    SINGULARITYENV_PGPORT="$pg_port" \
    SINGULARITYENV_PGDATA=/var/lib/postgresql/data \
    SINGULARITYENV_LANG=en_US.utf8 \
    singularity exec --cleanenv \
        -B "$stack/postgres:/var/lib/postgresql/data" \
        -B "$run/postgres:/var/run/postgresql" \
        -B "$stack/initdb:/docker-entrypoint-initdb.d:ro" \
        "$images/postgres.sif" docker-entrypoint.sh postgres \
        -c port="$pg_port" -c listen_addresses=127.0.0.1 \
        -c password_encryption=scram-sha-256 -c max_connections=200 \
        >> "$logs/postgres.log" 2>&1 &
    echo $! > "$run/postgres.pid"
}

start_neo4j() {
    mkdir -p "$stack/neo4j/data" "$stack/neo4j/logs" "$stack/neo4j/conf" "$run/neo4j" "$stack/neo4j/import"
    local sif="$images/neo4j.sif" conf="$stack/neo4j/conf"
    # Keep the image's logging files; write our own neo4j.conf every start (ports may change).
    if [ ! -f "$conf/server-logs.xml" ]; then
        singularity exec --cleanenv -B "$conf:/neo4j-conf" "$sif" sh -c 'cp /var/lib/neo4j/conf/*.xml /neo4j-conf/'
    fi
    cat > "$conf/neo4j.conf" <<EOF
# Written by scripts/cluster/services.sh (settings as docker-compose.local.yml).
server.directories.data=/data
server.directories.logs=/logs
server.directories.run=/neo4j-run
server.directories.import=/neo4j-import
server.default_listen_address=127.0.0.1
server.bolt.listen_address=127.0.0.1:$bolt_port
server.http.listen_address=127.0.0.1:$neo4j_http_port
server.https.enabled=false
dbms.usage_report.enabled=false
server.memory.heap.initial_size=512m
server.memory.heap.max_size=1G
server.memory.pagecache.size=512m
dbms.security.auth_enabled=true
EOF
    local binds=(-B "$stack/neo4j/data:/data" -B "$stack/neo4j/logs:/logs" -B "$conf:/neo4j-conf"
                 -B "$run/neo4j:/neo4j-run" -B "$stack/neo4j/import:/neo4j-import")
    if [ ! -d "$stack/neo4j/data/dbms" ]; then
        # First start: set the password from the secrets file (as NEO4J_AUTH does in Docker).
        SINGULARITYENV_NEO4J_CONF=/neo4j-conf SINGULARITYENV_LANG=C.UTF-8 \
        SINGULARITYENV_NEO4J_PW="$(secret NEO4J_ADMIN_PASSWORD)" \
        singularity exec --cleanenv "${binds[@]}" "$sif" \
            sh -c 'neo4j-admin dbms set-initial-password "$NEO4J_PW"' >> "$logs/neo4j.log" 2>&1
    fi
    SINGULARITYENV_NEO4J_CONF=/neo4j-conf SINGULARITYENV_LANG=C.UTF-8 \
    singularity exec --cleanenv "${binds[@]}" "$sif" neo4j console >> "$logs/neo4j.log" 2>&1 &
    echo $! > "$run/neo4j.pid"
}

start_redis() {
    mkdir -p "$stack/redis"
    SINGULARITYENV_LANG=C.UTF-8 \
    singularity exec --cleanenv -B "$stack/redis:/data" "$images/redis.sif" \
        redis-server --port "$redis_port" --bind 127.0.0.1 --dir /data --appendonly yes \
        >> "$logs/redis.log" 2>&1 &
    echo $! > "$run/redis.pid"
}

start_temporal() {
    # Temporal keeps its state in PostgreSQL, so PostgreSQL must be up first.
    wait_port postgres "$pg_port" 180
    local pw p="$temporal_port" m="$temporal_member_port"
    pw="$(secret ENGRAM_DB_PASSWORD)"
    # 1. Temporal's tables (as the temporal-schema service of docker-compose.local.yml;
    #    setup fails harmlessly when the schema exists, update brings it to the image's version).
    echo "== $(date '+%F %T') temporal schema" >> "$logs/temporal.log"
    SINGULARITYENV_SQL_PASSWORD="$pw" SINGULARITYENV_LANG=C.UTF-8 \
    singularity exec --cleanenv "$images/temporal-admin.sif" sh -c '
        set -e
        for db in temporal temporal_visibility; do
            sub=temporal; [ "$db" = temporal_visibility ] && sub=visibility
            dir=/etc/temporal/schema/postgresql/v12/$sub/versioned
            temporal-sql-tool --plugin postgres12 --endpoint 127.0.0.1 --port "$0" --user temporal_app \
                --database "$db" setup-schema --version 0.0 || true
            temporal-sql-tool --plugin postgres12 --endpoint 127.0.0.1 --port "$0" --user temporal_app \
                --database "$db" update-schema -d "$dir"
        done' "$pg_port" >> "$logs/temporal.log" 2>&1 \
        || { echo "  temporal schema setup failed; log: $logs/temporal.log" >&2; tail -n 20 "$logs/temporal.log" >&2; return 1; }
    # 2. The server (as the temporal service of docker-compose.local.yml).
    echo "== $(date '+%F %T') temporal server" >> "$logs/temporal.log"
    SINGULARITYENV_DB=postgres12 SINGULARITYENV_DB_PORT="$pg_port" SINGULARITYENV_DBNAME=temporal \
    SINGULARITYENV_POSTGRES_SEEDS=127.0.0.1 SINGULARITYENV_POSTGRES_USER=temporal_app \
    SINGULARITYENV_POSTGRES_PWD="$pw" \
    SINGULARITYENV_VISIBILITY_DBNAME=temporal_visibility SINGULARITYENV_VISIBILITY_DB_PORT="$pg_port" \
    SINGULARITYENV_VISIBILITY_POSTGRES_SEEDS=127.0.0.1 SINGULARITYENV_VISIBILITY_POSTGRES_USER=temporal_app \
    SINGULARITYENV_VISIBILITY_POSTGRES_PWD="$pw" \
    SINGULARITYENV_BIND_ON_IP=127.0.0.1 \
    SINGULARITYENV_DYNAMIC_CONFIG_FILE_PATH=/temporal-dynamicconfig/docker.yaml \
    SINGULARITYENV_FRONTEND_GRPC_PORT="$p" SINGULARITYENV_HISTORY_GRPC_PORT="$((p + 1))" \
    SINGULARITYENV_MATCHING_GRPC_PORT="$((p + 2))" SINGULARITYENV_WORKER_GRPC_PORT="$((p + 6))" \
    SINGULARITYENV_FRONTEND_HTTP_PORT="$((p + 10))" \
    SINGULARITYENV_FRONTEND_MEMBERSHIP_PORT="$m" SINGULARITYENV_HISTORY_MEMBERSHIP_PORT="$((m + 1))" \
    SINGULARITYENV_MATCHING_MEMBERSHIP_PORT="$((m + 2))" SINGULARITYENV_WORKER_MEMBERSHIP_PORT="$((m + 6))" \
    SINGULARITYENV_LANG=C.UTF-8 \
    singularity exec --cleanenv -B "$repo_root/deploy/temporal/dynamicconfig:/temporal-dynamicconfig:ro" \
        "$images/temporal-server.sif" temporal-server start \
        >> "$logs/temporal.log" 2>&1 &
    echo $! > "$run/temporal.pid"
}

# The namespace Engram uses (as the temporal-namespace service of docker-compose.local.yml).
ensure_namespace() {
    local i
    for ((i = 0; i < 24; i++)); do
        if SINGULARITYENV_TEMPORAL_ADDRESS="127.0.0.1:$temporal_port" SINGULARITYENV_LANG=C.UTF-8 \
            singularity exec --cleanenv "$images/temporal-admin.sif" sh -c \
            'temporal operator namespace describe --namespace engram-local > /dev/null 2>&1 ||
             temporal operator namespace create --namespace engram-local --retention 14d' \
            >> "$logs/temporal.log" 2>&1; then
            echo "  temporal namespace engram-local ready"
            return 0
        fi
        sleep 5
    done
    echo "  temporal namespace engram-local could not be created; log: $logs/temporal.log" >&2
    return 1
}

do_start() {
    mkdir -p "$run" "$logs"
    for f in postgres neo4j redis temporal-server temporal-admin; do
        [ -s "$images/$f.sif" ] || { echo "missing image $f.sif in $images (run pull_images.sh)" >&2; exit 1; }
    done
    echo "== starting services on $(hostname) (stack $stack)"
    local name port
    for name in postgres neo4j redis temporal; do
        port="$(port_of "$name")"
        if alive "$name"; then echo "  $name already running"; continue; fi
        if port_open "$port"; then
            echo "  port $port ($name) is already taken on this node; choose another (ENGRAM_*_PORT)" >&2
            exit 1
        fi
        "start_$name"
    done
    wait_port postgres "$pg_port" 120
    wait_port neo4j "$bolt_port" 180
    wait_port redis "$redis_port" 60
    wait_port temporal "$temporal_port" 180
    ensure_namespace
    echo "== all services ready"
}

port_of() {
    case "$1" in
        postgres) echo "$pg_port" ;; neo4j) echo "$bolt_port" ;;
        redis) echo "$redis_port" ;; temporal) echo "$temporal_port" ;;
    esac
}

do_status() {
    local name
    for name in postgres neo4j redis temporal; do
        if alive "$name" && port_open "$(port_of "$name")"; then
            echo "  $name: up (127.0.0.1:$(port_of "$name"))"
        elif alive "$name"; then
            echo "  $name: starting (process alive, port $(port_of "$name") not open yet)"
        else
            echo "  $name: down"
        fi
    done
}

do_stop() {
    local name pid i
    # Engram's own processes are stopped before this; Temporal before PostgreSQL (its storage).
    for name in temporal redis neo4j postgres; do
        alive "$name" || { rm -f "$run/$name.pid"; continue; }
        pid="$(cat "$run/$name.pid")"
        # PostgreSQL: SIGINT = fast shutdown (SIGTERM would wait for every client to leave).
        if [ "$name" = postgres ]; then kill -INT "$pid" 2>/dev/null || true; else kill -TERM "$pid" 2>/dev/null || true; fi
        # PostgreSQL/Neo4j need a few seconds for a clean shutdown.
        for ((i = 0; i < 60; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -0 "$pid" 2>/dev/null && { echo "  $name did not stop in 60 s; killing" >&2; kill -KILL "$pid" || true; }
        rm -f "$run/$name.pid"
        echo "  $name stopped"
    done
}

do_sql() {  # one statement as the postgres superuser; the password never appears in ps
    SINGULARITYENV_PGPASSWORD="$(secret POSTGRES_PASSWORD)" SINGULARITYENV_LANG=en_US.utf8 \
    singularity exec --cleanenv "$images/postgres.sif" \
        psql -h 127.0.0.1 -p "$pg_port" -U postgres -d "${ENGRAM_SQL_DB:-engram}" -tAc "$1"
}

case "$cmd" in
    start)  do_start ;;
    status) do_status ;;
    stop)   do_stop ;;
    sql)    do_sql "${2:?usage: $0 sql \"<statement>\"}" ;;
    *) echo "usage: $0 start|status|stop|sql  (see the header)" >&2; exit 2 ;;
esac
