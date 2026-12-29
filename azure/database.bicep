// The Postgres database for "Ask the morning note". azure/setup.sh makes it before the rest, because a region can be full.
param location string
param name string
@secure()
param password string

resource database 'Microsoft.DBforPostgreSQL/flexibleServers@2024-08-01' = {
  name: name
  location: location
  sku: { name: 'Standard_B1ms', tier: 'Burstable' }
  properties: {
    version: '17'
    administratorLogin: 'ask'
    administratorLoginPassword: password
    storage: { storageSizeGB: 32, autoGrow: 'Disabled' }
    backup: { backupRetentionDays: 7, geoRedundantBackup: 'Disabled' }
    highAvailability: { mode: 'Disabled' }
  }
  resource content 'databases' = { name: 'ask' }
  // Only addresses inside Azure can connect, and then they need the password.
  resource fromAzure 'firewallRules' = {
    name: 'azure'
    properties: { startIpAddress: '0.0.0.0', endIpAddress: '0.0.0.0' }
    dependsOn: [content] // Azure makes one at a time
  }
}

output host string = database.properties.fullyQualifiedDomainName
