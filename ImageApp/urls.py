from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="home"),
    path("index.html", views.index, name="index"),
    path("AdminLogin.html", views.AdminLogin, name="AdminLogin"),
    path("AdminLoginAction", views.AdminLoginAction, name="AdminLoginAction"),
    path("TrainModel", views.TrainModel, name="TrainModel"),
    path("DatasetStats", views.DatasetStats, name="DatasetStats"),
    path("HumanFaces", views.HumanFaces, name="HumanFaces"),
    path("HumanFacesAction", views.HumanFacesAction, name="HumanFacesAction"),
    path("TexttoImage", views.TexttoImage, name="TexttoImage"),
    path("TexttoImageAction", views.TexttoImageAction, name="TexttoImageAction"),
]