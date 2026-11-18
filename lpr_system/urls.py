from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.views.generic.base import RedirectView
from recognition import views # Import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('favicon.ico', RedirectView.as_view(url='/static/favicon.svg', permanent=False)),
    path('', include('users.urls')),
    path('recognition/', include('recognition.urls')),
    # Handle browser extension noise
    path('hybridaction/zybTrackerStatisticsAction', views.handle_browser_extension_request),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
