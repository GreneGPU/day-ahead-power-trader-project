#!/usr/bin/env bash
# Sets up "Ask the morning note" on Azure. Paste this in the Cloud Shell (Bash) at https://shell.azure.com:
#   git clone --depth 1 https://github.com/GreneGPU/day-ahead-power-trader-project && bash day-ahead-power-trader-project/azure/setup.sh
# It can be run again: it changes what is there instead of making a second one.
set -euo pipefail
cd "$(dirname "$0")"
GROUP=${GROUP:-ask-the-morning-note}
REGION=${REGION:-swedencentral}
IMAGE=${IMAGE:-ghcr.io/grenegpu/ask-the-morning-note:latest}
BUDGET=${BUDGET:-250}
LIMIT=${LIMIT:-100} # DKK a month for the model, and then the chat stops. The database costs 150 to 180 on top.
EMAIL=${EMAIL:-$(az account show --query user.name -o tsv)}
EMAIL=${EMAIL#live.com#} # how the Cloud Shell writes a private Microsoft account

echo "Subscription: $(az account show --query name -o tsv). Budget emails go to $EMAIL."
az extension add --name containerapp --upgrade --yes --only-show-errors
for provider in App CognitiveServices Consumption DBforPostgreSQL ManagedIdentity OperationalInsights Search; do
  az provider register --namespace "Microsoft.$provider" --wait --only-show-errors
done

# A small model that this account may use, from the best to the oldest, in the first region that has one. What each account
# may use differs a lot: a new pay-as-you-go account has some of the small models, and a free trial usually has none.
# The names of the limits come from Azure's own list of models. Limits are in thousands of tokens a minute.
MODEL=${MODEL:-gpt-5.4-mini gpt-5-mini gpt-5.4-nano gpt-5-nano gpt-4.1-mini}
LEAST=${LEAST:-30}
seen= found=
for AI_REGION in ${AI_REGION:-$REGION germanywestcentral francecentral westeurope norwayeast polandcentral eastus2}; do
  models=$(az cognitiveservices model list -l "$AI_REGION" -o json 2>/dev/null) || continue
  limits=$(az cognitiveservices usage list -l "$AI_REGION" -o json 2>/dev/null) || continue
  # Name, version, kind of deployment and limit of every OpenAI model here. "Data zone" keeps the text inside the EU, for
  # a region in the EU, so it comes last in the list and is chosen first.
  allowed=$(jq -rn --slurpfile models <(echo "$models") --slurpfile limits <(echo "$limits") '
    ($limits[0] | map({key: (.name.value | ascii_downcase), value: .limit}) | from_entries) as $limit
    | [$models[0][].model | select(.format == "OpenAI") | . as $m | .skus[]? | select(.name | IN("Standard", "GlobalStandard", "DataZoneStandard"))
       | {name: $m.name, version: $m.version, kind: .name, limit: (($limit[.usageName // "OpenAI.\(.name).\($m.name)" | ascii_downcase] // 0) | floor)}]
    | unique | sort_by(.version, (.kind | {Standard: 0, GlobalStandard: 1, DataZoneStandard: 2}[.])) | .[] | "\(.name) \(.version) \(.kind) \(.limit)"')
  seen+=$(grep -E '(mini|nano|embedding-3-small) ' <<<"$allowed" | sed "s/^/  $AI_REGION /" || true)$'\n'
  embedding=$(awk -v least="$LEAST" '$1 == "text-embedding-3-small" && $4 >= least {print $3, $4}' <<<"$allowed" | tail -1)
  [[ -n $embedding ]] || continue
  for name in $MODEL; do
    found=$(awk -v name="$name" -v least="$LEAST" '$1 == name && $4 >= least' <<<"$allowed" | tail -1)
    [[ -n $found ]] && break 2
  done
done
if [[ -z $found ]]; then
  id=$(az account show --query id -o tsv)
  echo "No small GPT model can be used by this account yet. Nothing has been created."
  echo "Kind of subscription: $(az rest -u "/subscriptions/$id?api-version=2022-12-01" --query subscriptionPolicies.quotaId -o tsv 2>/dev/null)"
  echo "AI limits: $(az rest -u "/subscriptions/$id/providers/Microsoft.CognitiveServices/quotaTiers/default?api-version=2026-01-15-preview" --query properties -o json 2>/dev/null | jq -c . || true)"
  echo "Region, model, version, kind and limit (at least $LEAST is needed, for a chat model and for text-embedding-3-small):"
  echo "$seen"
  echo "Send all of this to Claude."
  exit 1
fi
read -r MODEL version kind limit <<<"$found"
read -r embeddingKind embeddingLimit <<<"$embedding"
smaller() { (($1 < 60)) && echo "$1" || echo 60; }

echo "Model: $MODEL ($version, $kind) in $AI_REGION. App in $REGION. The database comes first, and then the rest. This takes 10 to 20 minutes."
az group create -n "$GROUP" -l "$REGION" -o none
databasePassword=$(openssl rand -hex 24)

# The database. A region can be full or closed to new accounts, and Azure says so only when it tries, so go on to the next.
make_database() { # name, region
  az deployment group create -g "$GROUP" -n ask-database -f database.bicep -o none --only-show-errors \
    -p name="$1" location="$2" password="$databasePassword" 2>"$log"
}
remove_failed() { # name. Only for a server that could not be made, or that no app has used, so there is nothing in it.
  echo "Removing the empty database server $1, which Azure could not make."
  az postgres flexible-server delete -g "$GROUP" -n "$1" --yes -o none --only-show-errors 2>/dev/null || echo "Azure would not remove $1. Tell Claude."
}
log=$(mktemp)
servers=$(az resource list -g "$GROUP" --resource-type Microsoft.DBforPostgreSQL/flexibleServers --query "[?starts_with(name, 'ask-database-')].[name, location]" -o tsv)
apps=$(az resource list -g "$GROUP" --resource-type Microsoft.App/containerApps --query "[?name=='ask'].name" -o tsv)
database= full=
while read -r name region; do
  [[ -n $name ]] || continue
  if [[ -n $apps || $(az postgres flexible-server show -g "$GROUP" -n "$name" --query state -o tsv 2>/dev/null) == Ready ]]; then
    echo "Using the database that is already in $region."
    make_database "$name" "$region" || { cat "$log"; exit 1; }
    database=$name
    break
  fi
  remove_failed "$name" </dev/null
  full+=" $region"
done <<<"$servers"
if [[ -z $database ]]; then
  regions= later=
  for region in ${DATABASE_REGION:-$REGION northeurope germanywestcentral francecentral norwayeast polandcentral italynorth westeurope uksouth spaincentral}; do
    [[ " $full " == *" $region "* ]] && later+=" $region" || regions+=" $region"
  done
  for region in $regions $later; do
    echo "Making the database in $region. This can take 5 to 10 minutes."
    name=ask-database-$(printf '%s' "$(az group show -n "$GROUP" --query id -o tsv)$region" | sha256sum | cut -c1-13)
    if make_database "$name" "$region"; then
      database=$name
      break
    fi
    echo "Not possible in $region: $(grep -oE '"message": ?"[^"]*"' "$log" | tail -1 | cut -d'"' -f4 | grep . || head -c 600 "$log")"
    [[ -z $(az resource list -g "$GROUP" --resource-type Microsoft.DBforPostgreSQL/flexibleServers --query "[?name=='$name'].name" -o tsv) ]] || remove_failed "$name"
  done
fi
if [[ -z $database ]]; then
  echo "No region could make the database. Send all of this to Claude."
  exit 1
fi

echo "The database is ready. Now the model, the search and the app."
az deployment group create -g "$GROUP" -n ask -f main.bicep -o none -p \
  image="$IMAGE" model="$MODEL" modelVersion="$version" modelKind="$kind" modelCapacity="$(smaller "$limit")" \
  embeddingKind="$embeddingKind" embeddingCapacity="$(smaller "$embeddingLimit")" aiLocation="$AI_REGION" \
  databaseHost="$(az deployment group show -g "$GROUP" -n ask-database --query properties.outputs.host.value -o tsv)" \
  email="$EMAIL" budget="$BUDGET" dkkAMonth="$LIMIT" databasePassword="$databasePassword" readerPassword="$(openssl rand -hex 24)"

result() { az deployment group show -g "$GROUP" -n ask --query "properties.outputs.$1.value" -o tsv; }
echo
echo "Done. Send these four lines to Claude (none of them is a password):"
echo "ASK_ADDRESS=$(result address)"
echo "AZURE_CLIENT_ID=$(result deployerId)"
echo "AZURE_TENANT_ID=$(az account show --query tenantId -o tsv)"
echo "AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)"
