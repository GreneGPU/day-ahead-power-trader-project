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

# The newest small model this account may use here. Accounts still on the free trial usually have none.
MODEL=${MODEL:-}
for name in ${MODEL:-gpt-5.4-mini gpt-5-mini gpt-5.4-nano}; do
  limit=$(az cognitiveservices usage list -l "$REGION" --query "[?name.value=='OpenAI.GlobalStandard.$name'].limit | [0]" -o tsv)
  version=$(az cognitiveservices model list -l "$REGION" --query "[?model.name=='$name' && model.format=='OpenAI'].model.version | [-1]" -o tsv)
  if [[ -n $version && ${limit%.*} -ge 60 ]] 2>/dev/null; then MODEL=$name; break; fi
  version=
done
if [[ -z ${version:-} ]]; then
  echo "This account cannot use any of the small GPT models in $REGION yet. If it is a free trial, choose Upgrade on the subscription in the portal and run this again."
  exit 1
fi

# Not every region lets a new account make a database.
if [[ -z ${DATABASE_REGION:-} ]]; then
  for DATABASE_REGION in "$REGION" northeurope norwayeast westeurope germanywestcentral; do
    [[ -n $(az postgres flexible-server list-skus -l "$DATABASE_REGION" --query "[0].supportedServerEditions[?name=='Burstable'].name | [0]" -o tsv 2>/dev/null) ]] && break
  done
fi

echo "Model: $MODEL ($version). Region: $REGION, database in $DATABASE_REGION. This takes about 10 to 15 minutes."
az group create -n "$GROUP" -l "$REGION" -o none
az deployment group create -g "$GROUP" -n ask -f main.bicep -o none -p \
  image="$IMAGE" model="$MODEL" modelVersion="$version" databaseLocation="$DATABASE_REGION" email="$EMAIL" budget="$BUDGET" dkkAMonth="$LIMIT" \
  databasePassword="$(openssl rand -hex 24)" readerPassword="$(openssl rand -hex 24)"

result() { az deployment group show -g "$GROUP" -n ask --query "properties.outputs.$1.value" -o tsv; }
echo
echo "Done. Send these four lines to Claude (none of them is a password):"
echo "ASK_ADDRESS=$(result address)"
echo "AZURE_CLIENT_ID=$(result deployerId)"
echo "AZURE_TENANT_ID=$(az account show --query tenantId -o tsv)"
echo "AZURE_SUBSCRIPTION_ID=$(az account show --query id -o tsv)"
