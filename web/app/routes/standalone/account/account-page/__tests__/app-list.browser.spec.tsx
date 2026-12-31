import type { AppPartial } from '@dify/contracts/api/console/apps/types.gen'
import { seedAccountProfileQuery } from '@/test/console/account-profile'
import { seedFeatures, seedSystemFeatures } from '@/test/console/query-data'
import { QueryClientTestProvider } from '@/test/console/query-provider'
import { apiError, installFakeApi } from '@/test/fake-api'
import { createNuqsTestWrapper } from '@/test/nuqs-testing'
import { createTestQueryClient } from '@/test/query-client'
import AccountPage from '../index'
import { renderWithTokenMessages as render } from '../personal-access-tokens/__tests__/browser-test-env'

vi.unmock('react-i18next')

const apps = (count: number): AppPartial[] =>
  Array.from({ length: count }, (_, index) => ({
    id: `app-${index + 1}`,
    name: `App ${index + 1}`,
    mode: 'workflow',
    icon_url: null,
  }))

async function renderAccountPage(appCount: number) {
  const allApps = apps(appCount)
  const fake = installFakeApi({
    console: {
      apps: {
        get: (input) => {
          const { page = 1, limit = 20 } = input?.query ?? {}
          return {
            data: allApps.slice((page - 1) * limit, page * limit),
            page,
            limit,
            total: allApps.length,
            has_more: page * limit < allApps.length,
          }
        },
      },
      account: {
        personalAccessTokens: {
          get: () => ({ data: [], page: 1, limit: 20, total: 0, has_more: false }),
        },
        mcpServer: {
          get: () => ({ mcp_enabled: false, mcp_url: '' }),
          connections: { get: () => ({ data: [], limit: 50 }) },
        },
      },
      workspaces: { get: () => ({ workspaces: [] }) },
    },
  })
  onTestFinished(fake)
  const client = createTestQueryClient()
  seedSystemFeatures(client)
  seedFeatures(client, { education: { enabled: false } })
  seedAccountProfileQuery(client, { name: 'Alice' })
  const { wrapper: UrlState } = createNuqsTestWrapper()
  const screen = await render(
    <QueryClientTestProvider queryClient={client}>
      <UrlState>
        <AccountPage />
      </UrlState>
    </QueryClientTestProvider>,
  )
  return { fake, screen }
}

it('counts every app and loads the ones after the first 100, retrying a failed page', async () => {
  const { fake, screen } = await renderAccountPage(150)

  await screen.getByRole('button', { name: 'Show 150 apps' }).click()
  await expect.element(screen.getByText('App 100', { exact: true })).toBeInTheDocument()
  await expect.element(screen.getByText('App 101', { exact: true })).not.toBeInTheDocument()

  fake.console.apps.get.mockImplementationOnce(() => {
    throw apiError({ status: 503, message: 'Unavailable' })
  })
  await screen.getByRole('button', { name: 'Load more' }).click()
  await screen.getByRole('button', { name: "Couldn't load more. Retry" }).click()

  await expect.element(screen.getByText('App 150', { exact: true })).toBeInTheDocument()
  await expect.element(screen.getByText('App 1', { exact: true })).toBeInTheDocument()
  await expect.element(screen.getByRole('button', { name: /load more/i })).not.toBeInTheDocument()
})

it('offers no further page when every app fits in the first one', async () => {
  const { screen } = await renderAccountPage(2)

  await screen.getByRole('button', { name: 'Show 2 apps' }).click()
  await expect.element(screen.getByText('App 2', { exact: true })).toBeInTheDocument()
  await expect.element(screen.getByRole('button', { name: 'Load more' })).not.toBeInTheDocument()
})
