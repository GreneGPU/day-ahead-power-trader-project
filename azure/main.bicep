// Everything "Ask the morning note" needs on Azure. Run it with azure/setup.sh.
// The app signs in to the model and the search as itself, so there are no keys for those anywhere.
param location string = resourceGroup().location
@description('New accounts cannot create a database in every region, so it can be placed in another one.')
param databaseLocation string = location
@description('New accounts cannot use the models from every region either.')
param aiLocation string = location
param image string
param model string
param modelVersion string
@description('Thousands of tokens a minute.')
param modelCapacity int = 60
param embeddingCapacity int = 60
@allowed(['Standard', 'GlobalStandard', 'DataZoneStandard'])
param modelKind string
@allowed(['Standard', 'GlobalStandard', 'DataZoneStandard'])
param embeddingKind string
param site string = 'https://greneportfolio.vercel.app'
param repository string = 'GreneGPU/day-ahead-power-trader-project'
param questionsADay int = 20
param questionsEach int = 5
@description('The app stops answering when the model has cost this much in a month, in DKK with VAT.')
param dkkAMonth int = 200
@description('Azure writes to this address when a month passes half of the budget, and when it is spent. It does not stop anything by itself.')
param email string
@description('For a month, in the currency of the Azure account.')
param budget int
param budgetStart string = utcNow('yyyy-MM-01')
@secure()
param databasePassword string
@secure()
param readerPassword string

var suffix = uniqueString(resourceGroup().id)
var roles = {
  useModel: '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd' // Cognitive Services OpenAI User
  changeIndex: '7ca78c08-252a-4471-8644-bb5ff32d4ba0' // Search Service Contributor
  changeDocuments: '8ebe5a00-799e-43f5-93ac-243d3dce84a7' // Search Index Data Contributor
  contributor: 'b24988ac-6180-42a0-ab88-20f7382dd24c'
}

resource appIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'ask-app'
  location: location
}

// The model that answers, and the one that turns text into vectors.
resource ai 'Microsoft.CognitiveServices/accounts@2024-10-01' = {
  name: 'ask-ai-${uniqueString(resourceGroup().id, aiLocation)}'
  location: aiLocation
  kind: 'AIServices'
  sku: { name: 'S0' }
  properties: { customSubDomainName: 'ask-ai-${uniqueString(resourceGroup().id, aiLocation)}', disableLocalAuth: true, publicNetworkAccess: 'Enabled' }
}
resource chatModel 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = {
  parent: ai
  name: 'chat'
  sku: { name: modelKind, capacity: modelCapacity }
  properties: { model: { format: 'OpenAI', name: model, version: modelVersion }, versionUpgradeOption: 'OnceCurrentVersionExpired' }
}
resource embeddingModel 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = {
  parent: ai
  name: 'embedding'
  sku: { name: embeddingKind, capacity: embeddingCapacity }
  properties: { model: { format: 'OpenAI', name: 'text-embedding-3-small', version: '1' } }
  dependsOn: [chatModel] // Azure makes one at a time
}
resource mayUseModel 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: ai
  name: guid(ai.id, appIdentity.id, roles.useModel)
  properties: { principalId: appIdentity.properties.principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.useModel) }
}

resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: 'ask-search-${suffix}'
  location: location
  sku: { name: 'free' }
  properties: { authOptions: { aadOrApiKey: { aadAuthFailureMode: 'http403' } } }
}
resource mayUseSearch 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for role in [roles.changeIndex, roles.changeDocuments]: {
  scope: search
  name: guid(search.id, appIdentity.id, role)
  properties: { principalId: appIdentity.properties.principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', role) }
}]

resource database 'Microsoft.DBforPostgreSQL/flexibleServers@2024-08-01' = {
  name: 'ask-database-${suffix}'
  location: databaseLocation
  sku: { name: 'Standard_B1ms', tier: 'Burstable' }
  properties: {
    version: '17'
    administratorLogin: 'ask'
    administratorLoginPassword: databasePassword
    storage: { storageSizeGB: 32, autoGrow: 'Disabled' }
    backup: { backupRetentionDays: 7, geoRedundantBackup: 'Disabled' }
    highAvailability: { mode: 'Disabled' }
  }
  resource content 'databases' = { name: 'ask' }
  // Only addresses inside Azure can connect, and then they need the password.
  resource fromAzure 'firewallRules' = { name: 'azure', properties: { startIpAddress: '0.0.0.0', endIpAddress: '0.0.0.0' } }
}

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'ask-logs'
  location: location
  properties: { sku: { name: 'PerGB2018' }, retentionInDays: 30, workspaceCapping: { dailyQuotaGb: json('0.1') } }
}
resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: 'ask-environment'
  location: location
  properties: { appLogsConfiguration: { destination: 'log-analytics', logAnalyticsConfiguration: { customerId: logs.properties.customerId, sharedKey: logs.listKeys().primarySharedKey } } }
}
resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: 'ask'
  location: location
  identity: { type: 'UserAssigned', userAssignedIdentities: { '${appIdentity.id}': {} } }
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      ingress: { external: true, targetPort: 8000, allowInsecure: false }
      secrets: [
        { name: 'database-url', value: 'postgresql://ask:${databasePassword}@${database.properties.fullyQualifiedDomainName}/ask?sslmode=require' }
        { name: 'reader-password', value: readerPassword }
      ]
    }
    template: {
      containers: [
        {
          name: 'ask'
          image: image
          resources: { cpu: json('0.5'), memory: '1Gi' }
          env: [
            { name: 'ASK_DATABASE_URL', secretRef: 'database-url' }
            { name: 'ASK_READER_PASSWORD', secretRef: 'reader-password' }
            { name: 'ASK_SOURCE', value: 'https://raw.githubusercontent.com/${repository}/main' }
            { name: 'ASK_SITE', value: site }
            { name: 'ASK_QUESTIONS_A_DAY', value: string(questionsADay) }
            { name: 'ASK_QUESTIONS_EACH', value: string(questionsEach) }
            { name: 'ASK_DKK_A_MONTH', value: string(dkkAMonth) }
            // Dollars per million tokens for gpt-5.4-mini, the most expensive one here, and 10% more for staying in one zone.
            { name: 'ASK_DOLLARS_INPUT', value: '0.825' }
            { name: 'ASK_DOLLARS_OUTPUT', value: '4.95' }
            { name: 'ASK_MODEL_URL', value: 'https://${ai.properties.customSubDomainName}.openai.azure.com/openai/v1/' }
            { name: 'ASK_MODEL', value: chatModel.name }
            { name: 'ASK_MODEL_REASONS', value: startsWith(model, 'gpt-4') ? 'no' : 'yes' }
            { name: 'ASK_EMBEDDING_MODEL', value: embeddingModel.name }
            { name: 'ASK_SEARCH_URL', value: 'https://${search.name}.search.windows.net' }
            { name: 'AZURE_CLIENT_ID', value: appIdentity.properties.clientId }
          ]
        }
      ]
      scale: { minReplicas: 0, maxReplicas: 1 } // asleep when nobody asks, which costs nothing
    }
  }
  dependsOn: [mayUseModel, mayUseSearch, database::content, database::fromAzure]
}

// GitHub may put a new version of the app here, but only from the main branch, and without a stored password.
resource deployer 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'ask-deployer'
  location: location
  resource github 'federatedIdentityCredentials' = {
    name: 'main'
    properties: { issuer: 'https://token.actions.githubusercontent.com', subject: 'repo:${repository}:ref:refs/heads/main', audiences: ['api://AzureADTokenExchange'] }
  }
}
resource mayDeploy 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: app
  name: guid(app.id, deployer.id, roles.contributor)
  properties: { principalId: deployer.properties.principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.contributor) }
}

resource warning 'Microsoft.Consumption/budgets@2023-11-01' = {
  name: 'ask-budget'
  properties: {
    category: 'Cost'
    amount: budget
    timeGrain: 'Monthly'
    timePeriod: { startDate: budgetStart }
    notifications: {
      half: { enabled: true, operator: 'GreaterThan', threshold: 50, contactEmails: [email] }
      all: { enabled: true, operator: 'GreaterThan', threshold: 100, contactEmails: [email] }
    }
  }
}

output address string = 'https://${app.properties.configuration.ingress.fqdn}'
output deployerId string = deployer.properties.clientId
