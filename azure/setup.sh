#!/usr/bin/env bash
# Sets up "Ask the morning note" on Azure. Paste this in the Cloud Shell (Bash) at https://shell.azure.com:
#   git clone --depth 1 https://github.com/GreneGPU/day-ahead-power-trader-project && bash day-ahead-power-trader-project/azure/setup.sh
# It can be run again: it changes what is there instead of making a second one.
set -euo pipefail
cd "$(dirname "$0")"
GROUP=${GROUP:-ask-the-morning-note}
REGION=${REGION:-swedencentral}
IMAGE=${IMAGE:-ghcr.io/grenegpu/ask-the-morning-note:latest}
BUDGET=${BUDGET:-100}
LIMIT=${LIMIT:-200} # DKK a month for the model, and then the chat stops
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

# Not every region lets a new account make a database.
if [[ -z ${DATABASE_REGION:-} ]]; then
  for DATABASE_REGION in "$REGION" northeurope norwayeast westeurope germanywestcentral; do
    [[ -n $(az postgres flexible-server list-skus -l "$DATABASE_REGION" --query "[0].supportedServerEditions[?name=='Burstable'].name | [0]" -o tsv 2>/dev/null) ]] && break
  done
fi

echo "Model: $MODEL ($version, $kind) in $AI_REGION. App in $REGION, database in $DATABASE_REGION. This takes about 10 to 15 minutes."
az group create -n "$GROUP" -l "$REGION" -o none
az deployment group create -g "$GROUP" -n ask -f main.bicep -o none -p \
  image="$IMAGE" model="$MODEL" modelVersion="$version" modelKind="$kind" modelCapacity="$(smaller "$limit")" \
  embeddingKind="$embeddingKind" embeddingCapacity="$(smaller "$embeddingLimit")" aiLocation="$AI_REGION" \
  databaseLocation="$DATABASE_REGION" email="$EMAIL" budget="$BUDGET" dkkAMonth="$LIMIT" \
  databasePassword="$(openssl rand -hex 24)" readerPassword="$(openssl rand -hex 24)"

result() { az deployment group show -g "$GROUP" -n ask --query "properties.outputs.$1.value" -o tsv; }
echo
echo "Done. Send these four lines to Claude (none of them is a password):"
echo "ASK_ADDRESS=$(result address)"
echo "AZURE_CLIENT_ID=$(result deployerId)"
echo "AZURE_TENANT_ID=$(az account show --query tenantId -o tsv)"
echo "AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)"
